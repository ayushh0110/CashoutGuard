"""Load / save the synthetic dataset (data/synthetic/*.jsonl, regenerated when missing).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import paths
from .models import Account, AccountLabel, Dataset, Event


def config_hash(config_path: Path = paths.GENERATOR_CONFIG) -> str:
    """Fingerprint of the generator config and code, so stale data is never reused."""
    h = hashlib.sha256(config_path.read_bytes())
    h.update((Path(__file__).parent / "generator" / "synthetic.py").read_bytes())
    return h.hexdigest()[:16]


def save_dataset(dataset: Dataset, directory: Path = paths.SYNTHETIC_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _dump(dataset.accounts, directory / "accounts.jsonl")
    _dump(dataset.events, directory / "events.jsonl")
    _dump(dataset.labels, directory / "labels.jsonl")
    (directory / "meta.json").write_text(json.dumps({"config_hash": config_hash()}) + "\n")


def load_dataset(directory: Path = paths.SYNTHETIC_DIR) -> Dataset:
    return Dataset(
        accounts=[Account.model_validate_json(line) for line in _lines(directory / "accounts.jsonl")],
        events=[Event.model_validate_json(line) for line in _lines(directory / "events.jsonl")],
        labels=[AccountLabel.model_validate_json(line) for line in _lines(directory / "labels.jsonl")],
    )


def load_or_generate(directory: Path = paths.SYNTHETIC_DIR) -> Dataset:
    """Load the dataset, regenerating it if missing or built from a different config."""
    meta = directory / "meta.json"
    fresh = meta.exists() and json.loads(meta.read_text()).get("config_hash") == config_hash()
    if not fresh:
        from .generator.synthetic import generate

        save_dataset(generate(), directory)
    return load_dataset(directory)


def _dump(rows: list, path: Path) -> None:  # type: ignore[type-arg]
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row.model_dump(mode="json"), sort_keys=True))
            fh.write("\n")


def _lines(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as fh:
        return [line for line in fh if line.strip()]
