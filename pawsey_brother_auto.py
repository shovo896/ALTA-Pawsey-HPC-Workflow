"""One-file Pawsey setup for the shared-task project.

Put this file in the same Windows folder as the notebook and (optionally)
train.csv and valid.csv, then run:

    python pawsey_brother_auto.py

The script does not save a Pawsey password or a Jupyter token.  OpenSSH may
ask for the Pawsey password a few times; that is expected.  Keep this window
open while using JupyterLab.  Press Ctrl+C when finished to stop the server,
close the tunnel, and release the GPU allocation.

Useful overrides:

    python pawsey_brother_auto.py --notebook "my_notebook.ipynb"
    python pawsey_brother_auto.py --no-upload

The default values are for the shared-task project.  Change them only if the
Pawsey project owner gives you different values.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Iterable
from urllib.parse import quote


DEFAULT_HOST = "setonix.pawsey.org.au"
DEFAULT_USER = "rifatreza"
DEFAULT_ACCOUNT = "pawsey1001-gpu"
DEFAULT_PARTITION = "gpu"
DEFAULT_TIME = "24:00:00"
DEFAULT_REMOTE_PROJECT = (
    "/scratch/pawsey1001/rifatreza/alta_shared_task_2026/code"
)
DEFAULT_MODULE = "pytorch/2.7.1-rocm6.3.3"
DEFAULT_REMOTE_PORT = 8890
DEFAULT_LOCAL_PORT = 8890
DEFAULT_NOTEBOOK_NAME = "fork-of-alta-shared-task-brain-pool (7).ipynb"

NODE_RE = re.compile(r"\bNodes\s+(nid\d+)\s+are ready for job\b", re.I)
TOKEN_RE = re.compile(
    r"https?://[^\s:/]+:(?P<port>\d+)/(?:lab|tree)\?token=(?P<token>[A-Za-z0-9_-]+)",
    re.I,
)


def ssh_options() -> list[str]:
    return [
        "-o",
        "ServerAliveInterval=60",
        "-o",
        "ServerAliveCountMax=10",
        "-o",
        "ConnectTimeout=30",
    ]


def check_programs() -> None:
    missing = [name for name in ("ssh", "scp") if shutil.which(name) is None]
    if missing:
        raise RuntimeError(
            "OpenSSH is missing from PATH: "
            + ", ".join(missing)
            + ". Install/enable Windows OpenSSH Client first."
        )


def run_checked(command: list[str], label: str) -> None:
    print(f"\n[{label}]", " ".join(command))
    result = subprocess.run(command)
    if result.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {result.returncode}.")


def choose_notebook(folder: Path, requested: str | None) -> Path:
    if requested:
        path = Path(requested)
        if not path.is_absolute():
            path = folder / path
        if not path.is_file():
            raise FileNotFoundError(f"Notebook not found: {path}")
        return path

    preferred = folder / DEFAULT_NOTEBOOK_NAME
    if preferred.is_file():
        return preferred

    notebooks = sorted(folder.glob("*.ipynb"))
    if len(notebooks) == 1:
        return notebooks[0]
    if not notebooks:
        raise FileNotFoundError(
            "No .ipynb file was found beside this script. "
            "Put the notebook in the same folder or use --notebook."
        )

    names = "\n".join(f"  - {item.name}" for item in notebooks)
    raise RuntimeError(
        "More than one notebook was found. Run again with --notebook followed "
        f"by the exact filename:\n{names}"
    )


def remote_mkdir(remote: str, project: str) -> None:
    run_checked(
        [
            "ssh",
            *ssh_options(),
            remote,
            f"mkdir -p {shlex.quote(project)}",
        ],
        "Create remote project directory",
    )


def upload_files(remote: str, project: str, files: Iterable[Path]) -> None:
    existing = [path for path in files if path.is_file()]
    if not existing:
        print("No local data files were found; continuing without upload.")
        return

    command = ["scp", *ssh_options(), *(str(path) for path in existing)]
    command.append(f"{remote}:{project}/")
    run_checked(command, "Upload notebook/data")


def build_remote_server_command(args: argparse.Namespace) -> str:
    project = shlex.quote(args.remote_project)
    module = shlex.quote(args.module)
    account = shlex.quote(args.account)
    partition = shlex.quote(args.partition)
    walltime = shlex.quote(args.time)

    jupyter = (
        "python3 -m jupyter lab --no-browser --ip=0.0.0.0 "
        f"--port={args.remote_port}"
    )

    # The allocation command intentionally does not request --ntasks=1.
    # On this Pawsey GPU partition, an explicit CPU request can conflict with
    # the GPU-to-CPU association and make salloc fail.
    allocation_body = (
        f"module load {module} && "
        f"mkdir -p {project} && cd {project} && "
        "if [ -n \"${SINGULARITY_CONTAINER:-}\" ] && "
        "command -v singularity >/dev/null 2>&1; then "
        "srun -N 1 -n 1 -c 8 --gres=gpu:1 "
        "singularity exec -e \"$SINGULARITY_CONTAINER\" "
        f"bash -lc {shlex.quote(jupyter)}; "
        f"else {jupyter}; fi"
    )

    return (
        f"salloc -N 1 --gres=gpu:1 -A {account} "
        f"--partition={partition} --time={walltime} "
        f"bash -lc {shlex.quote(allocation_body)}"
    )


class PawseySession:
    def __init__(self, args: argparse.Namespace, notebook: Path) -> None:
        self.args = args
        self.notebook = notebook
        self.remote = f"{args.user}@{args.host}"
        self.server: subprocess.Popen[str] | None = None
        self.tunnel: subprocess.Popen[str] | None = None
        self.node: str | None = None
        self.token: str | None = None
        self.opened = False

    def start_server(self) -> None:
        command = [
            "ssh",
            *ssh_options(),
            "-tt",
            self.remote,
            build_remote_server_command(self.args),
        ]
        print("\n[Start GPU/Jupyter]")
        print("The Pawsey password prompt is normal; the password is not stored.")
        self.server = subprocess.Popen(
            command,
            stdin=None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

    def start_tunnel(self) -> None:
        if not self.node or self.tunnel is not None:
            return

        command = [
            "ssh",
            *ssh_options(),
            "-o",
            "ExitOnForwardFailure=yes",
            "-N",
            "-L",
            f"{self.args.local_port}:{self.node}:{self.args.remote_port}",
            self.remote,
        ]
        print(
            f"\n[SSH tunnel] localhost:{self.args.local_port} "
            f"-> {self.node}:{self.args.remote_port}"
        )
        print("A second PowerShell window may ask for the Pawsey password.")
        flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0) if os.name == "nt" else 0
        self.tunnel = subprocess.Popen(command, creationflags=flags)

    def wait_for_local_port(self, timeout: float = 90.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(
                    ("127.0.0.1", self.args.local_port), timeout=1
                ):
                    return True
            except OSError:
                time.sleep(1)
        return False

    def open_notebook(self) -> None:
        if self.opened or not self.token:
            return

        print("Waiting for the local SSH tunnel...")
        if not self.wait_for_local_port():
            print(
                "The tunnel did not become ready within 90 seconds. "
                "Check the second SSH window for a password or error."
            )
            return

        notebook_url = quote(self.notebook.name, safe="")
        url = (
            f"http://127.0.0.1:{self.args.local_port}/lab/tree/"
            f"{notebook_url}?token={self.token}"
        )
        print(f"Opening notebook: {url}")
        if not self.args.no_browser:
            webbrowser.open(url)
        self.opened = True

    def run(self) -> int:
        self.start_server()
        assert self.server.stdout is not None

        try:
            while True:
                line = self.server.stdout.readline()
                if line:
                    clean = line.rstrip()
                    print(f"[remote] {clean}")

                    node_match = NODE_RE.search(clean)
                    if node_match:
                        self.node = node_match.group(1)
                        print(f"Compute node allocated: {self.node}")
                        self.start_tunnel()

                    token_match = TOKEN_RE.search(clean)
                    if token_match:
                        self.token = token_match.group("token")
                        self.open_notebook()

                if self.server.poll() is not None:
                    break

            code = self.server.returncode or 0
            if not self.opened and code == 0:
                print("Jupyter stopped before the notebook link was opened.")
            elif code != 0:
                print(f"Remote session ended with exit code {code}.")
            return code
        except KeyboardInterrupt:
            print("\nStopping the remote session...")
            return 0
        finally:
            self.cleanup()

    def cleanup(self) -> None:
        for process, name in ((self.tunnel, "SSH tunnel"), (self.server, "remote SSH")):
            if process is None or process.poll() is not None:
                continue
            print(f"Stopping {name}...")
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start the shared-task Pawsey GPU JupyterLab session."
    )
    parser.add_argument("--user", default=os.getenv("PAWSEY_USER", DEFAULT_USER))
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--account", default=DEFAULT_ACCOUNT)
    parser.add_argument("--partition", default=DEFAULT_PARTITION)
    parser.add_argument("--time", default=DEFAULT_TIME)
    parser.add_argument("--module", default=DEFAULT_MODULE)
    parser.add_argument("--remote-project", default=DEFAULT_REMOTE_PROJECT)
    parser.add_argument("--remote-port", type=int, default=DEFAULT_REMOTE_PORT)
    parser.add_argument("--local-port", type=int, default=DEFAULT_LOCAL_PORT)
    parser.add_argument("--notebook", default=None)
    parser.add_argument(
        "--no-upload",
        action="store_true",
        help="Do not upload the notebook/CSV files.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Print the notebook URL without opening a browser.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    folder = Path(__file__).resolve().parent
    notebook = choose_notebook(folder, args.notebook)

    print("Pawsey shared-task launcher")
    print(f"Local folder: {folder}")
    print(f"Notebook: {notebook.name}")
    print(f"Remote project: {args.remote_project}")
    print(f"GPU time: {args.time}")

    check_programs()
    remote = f"{args.user}@{args.host}"
    remote_mkdir(remote, args.remote_project)

    if not args.no_upload:
        upload_files(
            remote,
            args.remote_project,
            (notebook, folder / "train.csv", folder / "valid.csv"),
        )
    else:
        print("Upload skipped (--no-upload).")

    session = PawseySession(args, notebook)
    return session.run()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
