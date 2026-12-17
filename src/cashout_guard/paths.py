"""Filesystem anchors, relative to the repo root. Override data/config with env vars."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]

CONFIG_DIR: Path = Path(os.environ.get("CG_CONFIG_DIR", REPO_ROOT / "config"))
POLICIES_DIR: Path = Path(os.environ.get("CG_POLICIES_DIR", REPO_ROOT / "policies"))
DATA_DIR: Path = Path(os.environ.get("CG_DATA_DIR", REPO_ROOT / "data"))
SYNTHETIC_DIR: Path = DATA_DIR / "synthetic"
REPORTS_DIR: Path = Path(os.environ.get("CG_REPORTS_DIR", REPO_ROOT / "reports"))
DECISION_LOG: Path = DATA_DIR / "decisions.jsonl"

GENERATOR_CONFIG: Path = CONFIG_DIR / "generator.yaml"
LIVE_POLICY: Path = POLICIES_DIR / "v1.yaml"
