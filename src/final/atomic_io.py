"""Crash-safe file writes: readers see the old file or the new one, never half.

Each write goes to a uniquely named temporary file in the target directory,
is flushed to disk, and is then renamed over the target. A unique name matters:
a fixed ``.tmp`` suffix lets two concurrent writers interleave into one file.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping


def _replace_atomically(path: Path, write: Callable[[Path], None]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        write(temporary)
        with open(temporary, "rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(dict(payload), indent=2, sort_keys=True) + "\n"
    _replace_atomically(path, lambda target: target.write_text(text, encoding="utf-8"))


def dump_joblib_atomic(path: Path, value: Any) -> None:
    # Imported here so API images without joblib can still use the JSON writer.
    import joblib

    _replace_atomically(path, lambda target: joblib.dump(value, target))
