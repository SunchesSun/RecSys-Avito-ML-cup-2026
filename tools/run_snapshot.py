"""Small source/config snapshots for new runs; no training-library imports."""

import hashlib
import json
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("baselines", "training", "models", "data_loading", "evaluation", "tools")


def capture_run(output, config, project_root=PROJECT_ROOT):
    """Copy source files at run start, without touching old runs or large data."""
    output, project_root = Path(output), Path(project_root)
    destination = output / "source"
    destination.mkdir(parents=True, exist_ok=False)
    paths = list(project_root.glob("*.py"))
    for directory in SOURCE_DIRS:
        paths.extend((project_root / directory).rglob("*.py"))
    paths.append(project_root / "pyproject.toml")
    hashes = {}
    for path in sorted(set(paths)):
        if not path.is_file():
            continue
        relative = path.relative_to(project_root)
        content = path.read_bytes()
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        hashes[relative.as_posix()] = hashlib.sha256(content).hexdigest()
    versions = {}
    for package in ("torch", "pytorch-lightning", "numpy", "polars", "pyarrow", "catboost"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_fingerprint": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "files_sha256": hashes,
        "python": sys.version,
        "packages": versions,
        "argv": sys.argv,
        "scope": "Source/config files at run start; dataset and checkpoint contents are not hashed.",
    }
    (output / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    (output / "provenance.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest
