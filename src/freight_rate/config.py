"""Load the project's config.yaml into a plain dict.

Keeping this as a single, tiny utility means every script and notebook
reads configuration the same way, and there is exactly one place that
knows how to find config.yaml on disk.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load config.yaml and resolve relative paths to absolute ones."""
    path = Path(path)
    with path.open("r") as f:
        config = yaml.safe_load(f)

    root = path.resolve().parent
    for key, value in config["paths"].items():
        config["paths"][key] = str((root / value).resolve())

    return config
