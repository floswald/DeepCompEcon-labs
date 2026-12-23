"""Is the course software installed correctly? Run: uv run python check_install.py

This does not look at your answers in the labs, so you can run it at any time.
"""

import io
import platform
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

FOLDER = Path(__file__).parent


def check_packages() -> str:
    import marimo
    import matplotlib
    import numpy
    import torch

    return (f"torch {torch.__version__}, numpy {numpy.__version__}, "
            f"matplotlib {matplotlib.__version__}, marimo {marimo.__version__}")


def check_training() -> str:
    """A small network learns the 30 digits of Lab 1."""
    import torch
    from torch import nn

    from deepcompecon.digits import load_digits

    torch.manual_seed(0)
    images, digits = load_digits()
    network = nn.Sequential(nn.Linear(25, 32), nn.ReLU(), nn.Linear(32, 10))
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-2)
    start = time.perf_counter()
    for _ in range(500):
        loss = nn.functional.cross_entropy(network(images), digits)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    seconds = time.perf_counter() - start
    correct = int((network(images).argmax(dim=1) == digits).sum())
    if correct < 30:
        raise RuntimeError(f"the network reads only {correct} of 30 digits")
    return f"30 of 30 digits after 500 steps, {seconds:.1f} seconds"


def check_files_and_figures() -> str:
    import matplotlib

    matplotlib.use("Agg")
    from deepcompecon.olg import load_grid_solution
    from deepcompecon.plotting import plot_loss

    states = len(load_grid_solution(FOLDER / "labs/benchmarks/olg_3_cohorts.csv")[0])
    plot_loss([1.0, 0.1, 0.01]).savefig(io.BytesIO())
    return f"{states} grid states read, one figure drawn"


def check_marimo() -> str:
    """Start the notebook server on a free port, and ask it for a page."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    server = subprocess.Popen(
        [sys.executable, "-m", "marimo", "edit", "labs/lab1_digits.py", "--headless",
         "--no-token", "--host", "127.0.0.1", "--port", str(port)],
        cwd=FOLDER, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline and server.poll() is None:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}", timeout=5):
                    return "the notebook server answers"
            except (urllib.error.URLError, OSError):
                time.sleep(0.5)
        raise RuntimeError("the notebook server does not answer")
    finally:
        server.terminate()
        server.wait(timeout=20)


def main() -> int:
    print(f"Python {platform.python_version()} on {platform.platform()}\n")
    failed = False
    for name, check in [("Packages", check_packages), ("Training", check_training),
                        ("Files and figures", check_files_and_figures), ("marimo", check_marimo)]:
        try:
            print(f"[ok]     {name}: {check()}", flush=True)
        except Exception as problem:
            failed = True
            print(f"[FAILED] {name}: {type(problem).__name__}: {problem}", flush=True)
    print("\nSomething is missing. Send me everything printed above." if failed
          else "\nYou are ready. Next: uv run marimo edit labs/lab1_digits.py")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
