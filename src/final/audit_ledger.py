"""Append-only ledger that makes sealed audits single-use in code.

A sealed audit set only stays sealed if no second candidate is ever scored on
it. Report flags such as ``audit_used_for_selection: False`` cannot enforce
that, because the next iteration can simply open the same deterministic audit
again. The ledger records which candidate opened each audit dataset and
refuses any other candidate. Re-running the identical experiment is allowed,
because it reproduces the same candidate and therefore leaks nothing new.

The default ledger is tracked in Git next to the research decisions, so the
history of audit use survives clean checkouts.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT_LEDGER = (
    REPO_ROOT / "final" / "research_candidates" / "audit_ledger.jsonl"
)
LEDGER_SCHEMA = "sealed-audit-ledger-v1"

_LOCK = threading.Lock()


class AuditReuseError(RuntimeError):
    """Raised when a sealed audit would be opened for a second candidate."""


@dataclass(frozen=True)
class AuditOpening:
    audit_dataset_id: str
    candidate_id: str
    purpose: str
    opened_at: str
    first_opening: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_dataset_id": self.audit_dataset_id,
            "candidate_id": self.candidate_id,
            "purpose": self.purpose,
            "opened_at": self.opened_at,
            "first_opening": self.first_opening,
            "ledger_schema": LEDGER_SCHEMA,
        }


def read_ledger(ledger_path: Path = DEFAULT_AUDIT_LEDGER) -> list[dict[str, Any]]:
    path = Path(ledger_path)
    if not path.exists():
        return []
    entries = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AuditReuseError(
                f"audit ledger line {line_number} is not valid JSON"
            ) from exc
        if entry.get("schema") != LEDGER_SCHEMA:
            raise AuditReuseError(f"audit ledger line {line_number} has no schema")
        entries.append(entry)
    return entries


def open_sealed_audit(
    *,
    audit_dataset_id: str,
    candidate_id: str,
    purpose: str,
    ledger_path: Path = DEFAULT_AUDIT_LEDGER,
    now: datetime | None = None,
) -> AuditOpening:
    """Record that ``candidate_id`` is about to see ``audit_dataset_id``.

    Raises ``AuditReuseError`` if a different candidate already opened it.
    """
    if not audit_dataset_id or not candidate_id:
        raise ValueError("audit_dataset_id and candidate_id are required")
    path = Path(ledger_path)
    with _LOCK:
        for entry in read_ledger(path):
            if entry["audit_dataset_id"] != audit_dataset_id:
                continue
            if entry["candidate_id"] == candidate_id:
                return AuditOpening(
                    audit_dataset_id=audit_dataset_id,
                    candidate_id=candidate_id,
                    purpose=entry.get("purpose", purpose),
                    opened_at=entry["opened_at"],
                    first_opening=False,
                )
            raise AuditReuseError(
                f"sealed audit {audit_dataset_id} was already opened for "
                f"candidate {entry['candidate_id']}; generate a fresh audit "
                "set (new audit seed) to evaluate a different candidate"
            )
        opened_at = (now or datetime.now(timezone.utc)).isoformat()
        record = {
            "schema": LEDGER_SCHEMA,
            "audit_dataset_id": audit_dataset_id,
            "candidate_id": candidate_id,
            "purpose": purpose,
            "opened_at": opened_at,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    return AuditOpening(
        audit_dataset_id=audit_dataset_id,
        candidate_id=candidate_id,
        purpose=purpose,
        opened_at=opened_at,
        first_opening=True,
    )
