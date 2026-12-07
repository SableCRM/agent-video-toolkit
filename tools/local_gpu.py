"""Run a GPU tool on this machine instead of a cloud endpoint (`--cloud local`).

Each tool that supports it has a worker script in tools/local/ that declares its
own dependencies inline (PEP 723), so `uv run` builds it an isolated, cached
environment. That keeps MLX, mflux and their pins (Pillow 12+, transformers 5)
out of the project environment, where moviepy caps Pillow below 12.

A worker reads the same request the Modal app gets and writes the same response
(audio or images as base64), so a tool's download and QC code runs unchanged.
Local inputs travel as paths, not uploads: nothing goes to R2.

ACE-Step (music) is the exception: upstream pins its own torch and transformers
4.57, so it runs from a clone in ~/.video-toolkit/ with its own lockfile, set up by
`uv run tools/local_gpu.py install music_gen`.

Apple Silicon only for now (MLX). See docs/local-gpu.md.

    uv run tools/local_gpu.py doctor               # what this Mac can run locally
    uv run tools/local_gpu.py install music_gen    # clone and sync ACE-Step 1.5
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WORKERS_DIR = Path(__file__).resolve().parent / "local"

# tool name -> worker script in tools/local/
LOCAL_WORKERS = {
    "qwen3_tts": "qwen3_tts_worker.py",
    "flux2": "flux2_worker.py",
    "music_gen": "music_gen_worker.py",
}

# ACE-Step 1.5, at the tag and commit docker/modal-music-gen/app.py pins.
ACESTEP_REPO = "https://github.com/ACE-Step/ACE-Step-1.5.git"
ACESTEP_TAG = "v0.1.8"
ACESTEP_COMMIT = "dce621408bee8c31b4fcf4811682eb9359e1bc94"


def acestep_dir() -> Path:
    return Path(os.environ.get("LOCAL_ACESTEP_DIR", Path.home() / ".video-toolkit" / "acestep-1.5"))


def acestep_python() -> Path:
    return acestep_dir() / ".venv" / "bin" / "python"


def worker_command(tool_name: str) -> tuple[list[str] | None, str | None]:
    """The command that runs a tool's worker, or (None, why it can't run yet)."""
    worker = WORKERS_DIR / LOCAL_WORKERS[tool_name]
    if tool_name == "music_gen":
        if not acestep_python().exists():
            return None, ("ACE-Step 1.5 is not installed for local music. Run "
                          "`uv run tools/local_gpu.py install music_gen` (about 10 GB with the weights).")
        return [str(acestep_python()), str(worker)], None
    return ["uv", "run", "--quiet", "--script", str(worker)], None

# The env var that makes `local` the default provider for the tools above.
DEFAULT_ENV = "TOOLKIT_GPU"


def supported(tool_name: str) -> bool:
    return tool_name in LOCAL_WORKERS


def machine_ok() -> str | None:
    """None when this machine can run the MLX workers, else the reason it can't."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return (f"--cloud local needs an Apple Silicon Mac (MLX); this is {sys.platform}/{platform.machine()}. "
                "Use --cloud modal or --cloud runpod.")
    if not shutil.which("uv"):
        return "--cloud local runs its worker with uv, which is not on PATH (https://docs.astral.sh/uv/)."
    return None


def default_provider(tool_name: str, fallback: str | None = "modal") -> str | None:
    """The provider a tool uses when --cloud is not given.

    TOOLKIT_GPU=local (in .env or the shell) makes it `local` for the tools that
    have a worker; any other tool, or no setting, gets `fallback`.
    """
    choice = (os.environ.get(DEFAULT_ENV) or "").strip().lower()
    if choice == "local":
        return "local" if supported(tool_name) else fallback
    if choice in ("modal", "runpod"):
        return choice
    return fallback


def call_local(
    payload: dict,
    tool_name: str,
    timeout: int = 1800,
    progress_label: str = "Processing",
    progress=None,
) -> tuple[dict, float]:
    """Run a tool's local worker on one request. Returns (result, elapsed) like the cloud calls."""

    def _emit(stage, msg, level="dim", pct=None):
        if progress:
            progress.event(stage, msg, pct=pct, level=level)

    if not supported(tool_name):
        return {"error": f"{tool_name} has no local worker. Local tools: {', '.join(sorted(LOCAL_WORKERS))}."}, 0
    if reason := machine_ok():
        return {"error": reason}, 0

    cmd, why = worker_command(tool_name)
    if cmd is None:
        return {"error": why}, 0
    request = payload.get("input", payload) if isinstance(payload, dict) else payload
    request = {k: v for k, v in request.items() if k != "r2"}  # nothing leaves the machine

    start = time.time()
    with tempfile.TemporaryDirectory(prefix=f"local_{tool_name}_") as work:
        req_path = Path(work) / "request.json"
        res_path = Path(work) / "result.json"
        req_path.write_text(json.dumps(request))

        _emit("submit", f"{progress_label} on this Mac (the first run downloads the model)...", level="info")
        cmd = [*cmd, str(req_path), str(res_path)]
        ctx = (progress.heartbeat("waiting", f"{progress_label} locally... ({{elapsed:.0f}}s)")
               if progress else _null())
        try:
            with ctx:
                # The worker's own stderr (model download bars, step counts) passes through.
                # ACE-Step writes .cache/acestep/ into its working directory, so it runs in its own.
                cwd = acestep_dir() if tool_name == "music_gen" else None
                proc = subprocess.run(cmd, stdout=sys.stderr, timeout=timeout, cwd=cwd)
        except subprocess.TimeoutExpired:
            elapsed = time.time() - start
            _emit("error", f"Local worker timed out after {elapsed:.0f}s", level="error")
            return {"error": f"local {tool_name} worker timed out after {elapsed:.0f}s (raise --timeout)"}, elapsed

        elapsed = time.time() - start
        if res_path.exists():
            result = json.loads(res_path.read_text())
        else:
            result = {"error": f"local {tool_name} worker exited {proc.returncode} without a result (see the log above)"}

    if result.get("error"):
        _emit("error", f"Local worker failed: {result['error']}", level="error")
    else:
        _emit("complete", f"Completed in {elapsed:.1f}s on this Mac", pct=100, level="success")
    return result, elapsed


def install_acestep() -> int:
    """Clone ACE-Step 1.5 at the pinned tag and sync its lockfile. Safe to run again."""
    root = acestep_dir()
    if not (root / ".git").exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        print(f"Cloning ACE-Step 1.5 {ACESTEP_TAG} into {root}...")
        subprocess.run(["git", "clone", "--depth", "1", "--branch", ACESTEP_TAG, ACESTEP_REPO, str(root)], check=True)
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != ACESTEP_COMMIT:
        print(f"!! {root} is at {head[:12]}, not {ACESTEP_TAG} ({ACESTEP_COMMIT[:12]}). "
              "Move it aside or set LOCAL_ACESTEP_DIR, then run install again.", file=sys.stderr)
        return 1
    print("Syncing its environment (PyTorch, MLX; a few GB the first time)...")
    subprocess.run(["uv", "sync"], cwd=root, check=True)
    print("OK ACE-Step 1.5 is ready. The first music_gen.py --cloud local call downloads the weights (about 10 GB).")
    return 0


def doctor() -> int:
    """Report what this machine can run with --cloud local. Exit 0 when it can run any of it."""
    reason = machine_ok()
    default = default_provider("qwen3_tts", fallback=None)
    print(f"Machine: {sys.platform}/{platform.machine()} -> {'OK' if not reason else reason}")
    print(f"{DEFAULT_ENV}: {os.environ.get(DEFAULT_ENV) or '(not set)'}"
          f"{' (local is the default for the tools below)' if default == 'local' else ''}")
    for tool in sorted(LOCAL_WORKERS):
        cmd, why = worker_command(tool)
        print(f"  {tool:<10} {'ready' if cmd else why}")
    return 0 if not reason else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run GPU tools on this Mac (--cloud local).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="what this machine can run locally")
    inst = sub.add_parser("install", help="set up a tool that needs more than uv (music_gen: ACE-Step 1.5)")
    inst.add_argument("tool", choices=["music_gen"])
    args = parser.parse_args()
    if args.cmd == "doctor":
        return doctor()
    if reason := machine_ok():
        print(f"!! {reason}", file=sys.stderr)
        return 1
    return install_acestep()


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    sys.exit(main())
