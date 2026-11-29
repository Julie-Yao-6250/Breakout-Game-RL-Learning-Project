"""CSV logging and atomic PyTorch checkpoint helpers."""

import csv
import os
from pathlib import Path
import tempfile
from typing import Any

import torch


class CSVLogger:
    """Append dictionaries to a CSV file without duplicating its header."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames = None

        if self.path.exists() and self.path.stat().st_size > 0:
            with self.path.open(newline="", encoding="utf-8") as file:
                self._fieldnames = next(csv.reader(file))

    def log(self, row: dict) -> None:
        is_empty = not self.path.exists() or self.path.stat().st_size == 0
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())

        with self.path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self._fieldnames)
            if is_empty:
                writer.writeheader()
            writer.writerow(row)


def save_checkpoint(path, **state) -> None:
    """Atomically save a checkpoint by replacing it with a completed temp file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f"{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)

    try:
        torch.save(state, temporary_path)
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def load_checkpoint(path) -> dict[str, Any]:
    """Load a checkpoint on CPU, including non-weight training state."""

    return torch.load(path, map_location="cpu", weights_only=False)
