"""Helper functions for paths and files.

Every step also saves a manifest here, a small file that records how the results were made.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    """Main folder of the project."""
    return _REPO_ROOT


def resolve(path: str | Path) -> Path:
    """Turn a path inside the project into a full path."""
    p = Path(path)
    return p if p.is_absolute() else (_REPO_ROOT / p)


def relative_to_root(path: str | Path) -> str:
    """Turn a full path into a path inside the project."""
    p = Path(path)
    try:
        return p.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def ensure_dir(path: str | Path) -> Path:
    """Create a folder if it does not exist."""
    p = resolve(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def prepare_run_dir(path: str | Path, force: bool = False, resume: bool = False) -> Path:
    """Create a results folder. Old results are only touched with --force or --resume."""
    p = resolve(path)
    if p.exists() and any(p.iterdir()) and not (force or resume):
        raise FileExistsError(
            f"Run directory {p} already exists and is not empty; pass --force to overwrite or --resume to continue."
        )
    p.mkdir(parents=True, exist_ok=True)
    return p


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def write_json(path: str | Path, obj: Any) -> Path:
    """Save an object as JSON."""
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, cls=_NumpyEncoder)
    return p


def read_json(path: str | Path) -> Any:
    """Read a JSON file."""
    with resolve(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: str | Path, df: pd.DataFrame) -> Path:
    """Save a table as CSV without rounding."""
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, float_format="%.17g", lineterminator="\n")
    return p


def read_csv(path: str | Path) -> pd.DataFrame:
    """Read a table saved with write_csv()."""
    return pd.read_csv(resolve(path))


CHECKSUM_FILE = "CHECKSUMS.txt"
CHECKSUM_SUFFIXES = (".csv", ".npz", ".json", ".joblib", ".pt", ".md", ".tex")


def sha256sum(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 checksum of a file."""
    import hashlib

    h = hashlib.sha256()
    with resolve(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(root: str | Path, filename: str = CHECKSUM_FILE) -> Path:
    """Save the checksums of all result files in CHECKSUMS.txt."""
    r = resolve(root)
    lines = []
    for p in sorted(q for q in r.rglob("*") if q.is_file() and q.suffix in CHECKSUM_SUFFIXES and q.name != filename):
        lines.append(f"{sha256sum(p)}  {p.relative_to(r).as_posix()}")
    out = r / filename
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def verify_checksums(root: str | Path, filename: str = CHECKSUM_FILE) -> list[str]:
    """List the files that are missing or have changed."""
    r = resolve(root)
    bad: list[str] = []
    for line in (r / filename).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        p = r / rel
        if not p.exists() or sha256sum(p) != digest:
            bad.append(rel)
    return bad


def git_commit_hash() -> str | None:
    """Current git commit, or None if git is not available."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def package_versions() -> dict[str, str]:
    """Versions of the packages that can affect the numbers."""
    from importlib.metadata import PackageNotFoundError, version

    versions: dict[str, str] = {}
    for pkg in ("numpy", "scipy", "pandas", "scikit-learn", "shap", "torch", "matplotlib", "joblib", "psutil"):
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = "not installed"
    return versions


def utc_now() -> str:
    """Current time (UTC)."""
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def start_manifest(config: dict[str, Any], script: str, seeds: dict[str, int] | None = None) -> dict[str, Any]:
    """Start the manifest with the config, the seeds and the versions."""
    return {
        "script": script,
        "run_name": config.get("run_name"),
        "start_time": utc_now(),
        "end_time": None,
        "config": config,
        "seeds": seeds or {"root": config.get("seed")},
        "python_version": sys.version,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "git_commit": git_commit_hash(),
        "package_versions": package_versions(),
        "files_written": [],
    }


def finish_manifest(
    manifest: dict[str, Any], run_dir: str | Path, files: list[str | Path] | None = None, filename: str = "manifest.json"
) -> Path:
    """Add the end time and the list of files, then save the manifest."""
    manifest["end_time"] = utc_now()
    manifest["files_written"] = [relative_to_root(f) for f in (files or [])]
    return write_json(resolve(run_dir) / filename, manifest)
