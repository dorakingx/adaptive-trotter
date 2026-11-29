"""Run records: every experiment writes results/<run_id>/{meta.json, data.json|npz}."""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from importlib import metadata
from typing import Any, Dict, Optional

import numpy as np

PACKAGES = ("qiskit", "qiskit-aer", "numpy", "scipy", "matplotlib", "adaptive-trotter", "iqm-client")


def repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def results_dir() -> str:
    return os.path.join(repo_root(), "simulation", "results")


def figures_dir() -> str:
    return os.path.join(repo_root(), "simulation", "figures")


def _git_commit() -> str:
    try:
        root = repo_root()
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL).decode().strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _versions() -> Dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except Exception:
            out[p] = "not installed"
    return out


def _hardware() -> Dict[str, Any]:
    info = {"platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count()}
    try:
        info["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], stderr=subprocess.DEVNULL).decode().strip()
        info["memory_gb"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], stderr=subprocess.DEVNULL)) / 2**30
    except Exception:
        pass
    return info


def _command() -> str:
    """Command line without machine-specific absolute paths (a Jupyter kernel is recorded as 'jupyter-kernel')."""
    if not sys.argv or "ipykernel" in sys.argv[0]:
        return "jupyter-kernel"
    return " ".join([os.path.relpath(sys.argv[0]) if os.path.isabs(sys.argv[0]) else sys.argv[0]] + sys.argv[1:])


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, complex):
            return {"re": o.real, "im": o.imag}
        return super().default(o)


def dump_json(obj: Any, path: str) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, cls=_Encoder, indent=1)


def load_json(path: str) -> Any:
    with open(path) as f:
        return json.load(f)


class RunRecorder:
    """Context manager that stores parameters, provenance, data, runtime and errors of one run."""

    def __init__(self, name: str, params: Dict[str, Any], seed: Optional[int] = None, mode: str = "full",
                 out_root: Optional[str] = None):
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.name = name
        self.run_id = f"{name}-{mode}-{stamp}"
        self.dir = os.path.join(out_root or results_dir(), self.run_id)
        self.meta: Dict[str, Any] = {
            "run_id": self.run_id,
            "experiment": name,
            "mode": mode,
            "command": _command(),
            "started": _dt.datetime.now().astimezone().isoformat(),
            "git_commit": _git_commit(),
            "seed": seed,
            "versions": _versions(),
            "hardware": _hardware(),
            "params": params,
            "errors": [],
        }
        self.data: Dict[str, Any] = {}

    def __enter__(self) -> "RunRecorder":
        os.makedirs(self.dir, exist_ok=True)
        self._t0 = time.perf_counter()
        return self

    def log_error(self, msg: str) -> None:
        self.meta["errors"].append(msg)

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.meta["runtime_seconds"] = time.perf_counter() - self._t0
        self.meta["finished"] = _dt.datetime.now().astimezone().isoformat()
        if exc is not None:
            self.meta["errors"].append("".join(traceback.format_exception(exc_type, exc, tb)))
            self.meta["status"] = "failed"
        else:
            self.meta["status"] = "ok"
        dump_json(self.meta, os.path.join(self.dir, "meta.json"))
        dump_json(self.data, os.path.join(self.dir, "data.json"))
        # stable pointer to the latest successful run of this experiment and mode
        if exc is None:
            dump_json({"run_id": self.run_id}, os.path.join(os.path.dirname(self.dir), f"latest-{self.name}-{self.meta['mode']}.json"))
        return False


def load_latest(name: str, mode: str = "full", root: Optional[str] = None) -> Dict[str, Any]:
    """Load {'meta':..., 'data':...} of the latest successful run of an experiment."""
    root = root or results_dir()
    rid = load_json(os.path.join(root, f"latest-{name}-{mode}.json"))["run_id"]
    return {
        "meta": load_json(os.path.join(root, rid, "meta.json")),
        "data": load_json(os.path.join(root, rid, "data.json")),
    }
