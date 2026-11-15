r"""Start an interactive Pawsey GPU JupyterLab session from Windows.

The script intentionally does not store or pass a Pawsey password.  OpenSSH
will prompt for it in the terminal when the SSH connections are created.

Run from PowerShell:

    python .\start_pawsey_jupyter.py

The script requests one GPU on Setonix's gpu partition, starts JupyterLab
inside the configured ROCm/PyTorch environment, creates an SSH tunnel to the
allocated compute node, and opens the notebook in a browser.  Keep the
launcher PowerShell window open while the session is in use; closing it
releases the interactive allocation.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import signal
import socket
from urllib.parse import quote
import subprocess
import sys
import threading
import time
import webbrowser


DEFAULT_HOST = "setonix.pawsey.org.au"
DEFAULT_USER = "ashovo"
DEFAULT_PROJECT = "pawsey1001"
DEFAULT_ACCOUNT = "pawsey1001-gpu"
DEFAULT_PARTITION = "gpu"
DEFAULT_TIME = "24:00:00"
DEFAULT_REMOTE_PROJECT = "/scratch/pawsey1001/ashovo/nas-empathy/code/ALTA"
DEFAULT_VENV = "/software/projects/pawsey1001/ashovo/venvs/nas-empathy"
DEFAULT_PYTORCH_MODULE = "pytorch/2.7.1-rocm6.3.3"
DEFAULT_NOTEBOOK = "alta_v16_MANDATORY_QWEN_pawsey_local14b_2gpu.ipynb"
DEFAULT_PORT = 8890
GPU_COUNT = 2

# Keep both SSH connections alive during periods when the notebook is idle.
# IPQoS=none avoids some networks dropping the default interactive SSH QoS.
# The Windows tunnel is additionally restarted after a transient reset.
SSH_KEEPALIVE_OPTIONS = [
    "-o",
    "ServerAliveInterval=20",
    "-o",
    "ServerAliveCountMax=90",
    "-o",
    "TCPKeepAlive=yes",
    "-o",
    "IPQoS=none",
    "-o",
    "ConnectTimeout=30",
    "-o",
    "ConnectionAttempts=3",
]


NODE_RE = re.compile(r"Nodes\s+(nid\d+)\s+are ready for job", re.IGNORECASE)
TOKEN_RE = re.compile(
    # Jupyter prints the compute-node URL before the localhost URL.  Only
    # use the localhost URL to open the browser, after the SSH tunnel exists.
    r"https?://(?:127\.0\.0\.1|localhost):(?P<port>\d+)/lab\?token=(?P<token>[A-Za-z0-9_-]+)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default=os.getenv("PAWSEY_USER", DEFAULT_USER))
    parser.add_argument("--host", default=os.getenv("PAWSEY_HOST", DEFAULT_HOST))
    parser.add_argument("--account", default=os.getenv("PAWSEY_ACCOUNT", DEFAULT_ACCOUNT))
    parser.add_argument("--partition", default=os.getenv("PAWSEY_PARTITION", DEFAULT_PARTITION))
    parser.add_argument("--time", default=os.getenv("PAWSEY_TIME", DEFAULT_TIME))
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--notebook", default=DEFAULT_NOTEBOOK)
    parser.add_argument("--gpus", type=int, default=GPU_COUNT)
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args()


def shell_quote(value: str) -> str:
    """Quote a string for the bash command executed on Setonix."""

    return shlex.quote(value)


def build_remote_command(args: argparse.Namespace) -> str:
    venv = DEFAULT_VENV
    project = DEFAULT_REMOTE_PROJECT
    kernel_name = "pawsey-pytorch-alta"
    kernel_display = "Python (Pawsey PyTorch/ROCm)"

    # The Pawsey PyTorch module provides a container-aware python3 wrapper.
    # The venv was created from inside that container, so activate it inside
    # the container as well.  Calling $VENV/bin/python directly on the host
    # can select the host Python and fail before Jupyter starts.
    container_command = " && ".join(
        [
            f"source {shell_quote(f'{venv}/bin/activate')}",
            (
                "python3 -m ipykernel install --user "
                f"--name {shell_quote(kernel_name)} "
                f"--display-name {shell_quote(kernel_display)}"
            ),
            (
                "python3 -m jupyter lab --no-browser --ip=0.0.0.0 "
                f"--port={args.port}"
            ),
        ]
    )

    inner = " && ".join(
        [
            f"module load {shell_quote(DEFAULT_PYTORCH_MODULE)}",
            f"cd {shell_quote(project)}",
            'export TMPDIR="/tmp/${USER}-${SLURM_JOB_ID}"',
            'mkdir -p "$TMPDIR"',
            (
                f"srun -N 1 -n 1 -c {8 * args.gpus} "
                f"--gres=gpu:{args.gpus} "
                f"--gpus-per-task={args.gpus} --gpu-bind=closest "
                "singularity exec -e \"$SINGULARITY_CONTAINER\" "
                f"bash -lc {shell_quote(container_command)}"
            ),
        ]
    )

    # salloc runs the command on the allocated compute node.  The outer
    # bash -lc loads modules and keeps the complete environment in one job.
    return (
        f"salloc -N 1 --gres=gpu:{args.gpus} --ntasks={args.gpus} "
        f"-A {shell_quote(args.account)} "
        f"--partition={shell_quote(args.partition)} "
        f"--time={shell_quote(args.time)} "
        f"bash -lc {shell_quote(inner)}"
    )


class Session:
    def __init__(self) -> None:
        self.server: subprocess.Popen[str] | None = None
        self.tunnel: subprocess.Popen[str] | None = None
        self._tunnel_started = threading.Event()
        self._browser_opened = threading.Event()
        self._tunnel_forwarded = False

    def cleanup(self, *_args: object) -> None:
        print("\nStopping tunnel and releasing the GPU allocation...")
        for process in (self.tunnel, self.server):
            if process is not None and process.poll() is None:
                process.terminate()

        deadline = time.monotonic() + 5
        for process in (self.tunnel, self.server):
            if process is None or process.poll() is not None:
                continue
            remaining = max(0.1, deadline - time.monotonic())
            try:
                process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                process.kill()

    def start_tunnel(self, args: argparse.Namespace, node: str) -> None:
        if self._tunnel_started.is_set():
            return

        tunnel_command = [
            "ssh",
            *SSH_KEEPALIVE_OPTIONS,
            "-o",
            "ExitOnForwardFailure=yes",
            "-N",
            "-L",
            f"{args.port}:{node}:{args.port}",
            f"{args.user}@{args.host}",
        ]
        print(
            f"\nStarting SSH tunnel localhost:{args.port} -> {node}:{args.port}."
        )
        print(
            "A separate PowerShell window will open for this tunnel. "
            "Enter the Pawsey password there if requested."
        )
        tunnel_options: dict[str, object] = {"stdin": None, "stdout": None, "stderr": None, "text": True}
        if os.name == "nt":
            tunnel_options["creationflags"] = subprocess.CREATE_NEW_CONSOLE
            # A tunnel reset is common on Wi-Fi/mobile networks.  Keep the
            # PowerShell window open and reconnect after a short delay.  SSH
            # keys make this completely unattended; password authentication
            # will prompt again only after an actual reconnect.
            quoted = subprocess.list2cmdline(tunnel_command)
            retry_command = (
                "$ErrorActionPreference='Continue'; "
                "while ($true) { "
                f"& {quoted}; $exitCode=$LASTEXITCODE; "
                "Write-Host \"Tunnel stopped (exit $exitCode). Retrying in 10 seconds...\" -ForegroundColor Yellow; "
                "Start-Sleep -Seconds 10 "
                "}"
            )
            self.tunnel = subprocess.Popen(
                ["powershell", "-NoLogo", "-NoExit", "-Command", retry_command],
                **tunnel_options,
            )
        else:
            self.tunnel = subprocess.Popen(tunnel_command, **tunnel_options)

        self._tunnel_forwarded = True
        self._tunnel_started.set()

    def open_browser(self, args: argparse.Namespace, token: str) -> None:
        if self._browser_opened.is_set() or args.no_browser:
            return

        # Do not open the browser until the port-forward is installed and
        # localhost is actually accepting connections.
        print("Waiting for the local SSH tunnel to become ready...")
        if not self._tunnel_forwarded:
            print(
                "The SSH port-forward was not installed. "
                "Check the SSH error printed in the terminal."
            )
            return

        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if self.tunnel is not None and self.tunnel.poll() is not None:
                print(
                    "The tunnel PowerShell window closed before localhost "
                    "became reachable. Check its SSH error."
                )
                return
            try:
                with socket.create_connection(("127.0.0.1", args.port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            print(
                f"localhost:{args.port} did not become reachable within 60 seconds. "
                "Check the tunnel PowerShell window for an SSH error."
            )
            return

        if args.notebook:
            notebook = quote(args.notebook.lstrip("/\\"), safe="/")
            url = f"http://127.0.0.1:{args.port}/lab/tree/{notebook}?token={token}"
        else:
            url = f"http://127.0.0.1:{args.port}/lab?token={token}"
        print(f"\nOpening JupyterLab: {url}")
        time.sleep(1)
        webbrowser.open(url)
        self._browser_opened.set()


def main() -> int:
    args = parse_args()
    if shutil.which("ssh") is None:
        print("OpenSSH was not found on PATH. Install/enable Windows OpenSSH first.", file=sys.stderr)
        return 2

    print(
        f"Requesting {args.gpus} GPU(s) on {args.partition} for {args.time}"
    )
    print("SSH password will be requested by OpenSSH and is not stored by this script.\n")

    remote_command = build_remote_command(args)
    session = Session()
    ssh_command = [
        "ssh",
        *SSH_KEEPALIVE_OPTIONS,
        "-tt",
        f"{args.user}@{args.host}",
        remote_command,
    ]
    signal.signal(signal.SIGINT, session.cleanup)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, session.cleanup)

    try:
        session.server = subprocess.Popen(
            ssh_command,
            stdin=None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        assert session.server.stdout is not None
        for line in session.server.stdout:
            print(line, end="")

            node_match = NODE_RE.search(line)
            if node_match:
                session.start_tunnel(args, node_match.group(1))

            token_match = TOKEN_RE.search(line)
            if token_match:
                session.open_browser(args, token_match.group("token"))

        return_code = session.server.wait()
        if return_code and session.tunnel is not None and session.tunnel.poll() is None:
            print(f"\nRemote Jupyter process ended with exit code {return_code}.")
        return return_code
    except KeyboardInterrupt:
        return 130
    finally:
        session.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
