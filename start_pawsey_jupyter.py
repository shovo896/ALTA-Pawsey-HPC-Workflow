r"""Start an interactive Pawsey GPU JupyterLab session from Windows.

The script intentionally does not store or pass a Pawsey password.  OpenSSH
will prompt for it in the terminal when the SSH connections are created.

Run from PowerShell:

    python .\start_pawsey_jupyter.py

The script requests one GPU on Setonix's gpu-dev partition, starts JupyterLab
inside the configured ROCm/PyTorch environment, creates an SSH tunnel to the
allocated compute node, and opens the notebook in a browser.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import signal
import socket
import tempfile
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
DEFAULT_PARTITION = "gpu-dev"
DEFAULT_TIME = "04:00:00"
DEFAULT_REMOTE_PROJECT = "/scratch/pawsey1001/ashovo/nas-empathy/code/ALTA"
DEFAULT_VENV = "/software/projects/pawsey1001/ashovo/venvs/nas-empathy"
DEFAULT_PYTORCH_MODULE = "pytorch/2.7.1-rocm6.3.3"
DEFAULT_NOTEBOOK = "alta_final1.ipynb"
DEFAULT_PORT = 8888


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
                "srun -N 1 -n 1 -c 8 --gres=gpu:1 "
                "singularity exec -e \"$SINGULARITY_CONTAINER\" "
                f"bash -lc {shell_quote(container_command)}"
            ),
        ]
    )

    # salloc runs the command on the allocated compute node.  The outer
    # bash -lc loads modules and keeps the complete environment in one job.
    return (
        "salloc -N 1 --gres=gpu:1 --ntasks=1 "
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
        self.control_target: str | None = None
        self.control_dir = tempfile.mkdtemp(prefix="pawsey-alta-")
        self.control_path = os.path.join(self.control_dir, "control")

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

        # Close the local SSH control master if it is still present.
        if self.control_target:
            subprocess.run(
                [
                    "ssh",
                    "-S",
                    self.control_path,
                    "-O",
                    "exit",
                    self.control_target,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        shutil.rmtree(self.control_dir, ignore_errors=True)

    def start_tunnel(self, args: argparse.Namespace, node: str) -> None:
        if self._tunnel_started.is_set():
            return

        tunnel_command = [
            "ssh",
            "-o",
            "ExitOnForwardFailure=yes",
            "-S",
            self.control_path,
            "-O",
            "forward",
            "-L",
            f"{args.port}:{node}:{args.port}",
            f"{args.user}@{args.host}",
        ]
        print(
            f"\nStarting SSH tunnel localhost:{args.port} -> {node}:{args.port}."
        )
        print(
            "Using the existing authenticated SSH connection; "
            "no second password should be required."
        )
        result = subprocess.run(
            tunnel_command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode != 0:
            details = (result.stderr or result.stdout).strip()
            print(f"SSH port-forward request failed: {details}")
            return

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
            try:
                with socket.create_connection(("127.0.0.1", args.port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            print(
                f"localhost:{args.port} did not become reachable within 60 seconds. "
                "Check the SSH port-forward error in the terminal."
            )
            return

        notebook = quote(args.notebook.lstrip("/\\"), safe="/")
        url = f"http://127.0.0.1:{args.port}/lab/tree/{notebook}?token={token}"
        print(f"\nOpening JupyterLab: {url}")
        time.sleep(1)
        webbrowser.open(url)
        self._browser_opened.set()


def main() -> int:
    args = parse_args()
    if shutil.which("ssh") is None:
        print("OpenSSH was not found on PATH. Install/enable Windows OpenSSH first.", file=sys.stderr)
        return 2

    print(f"Requesting {args.partition} GPU time: {args.time}")
    print("SSH password will be requested by OpenSSH and is not stored by this script.\n")

    remote_command = build_remote_command(args)
    session = Session()
    session.control_target = f"{args.user}@{args.host}"
    ssh_command = [
        "ssh",
        "-tt",
        "-M",
        "-S",
        session.control_path,
        "-o",
        "ControlPersist=60",
        session.control_target,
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
