import csv
from pathlib import Path
from typing import Dict, List


def load_claims(path: Path) -> List[dict]:
    """Loads claims.csv or sample_claims.csv. Returns list of dict rows.
    Works whether the file has only the 4 input columns or also the 10
    ground-truth output columns appended (sample_claims.csv has both)."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_user_history(path: Path) -> Dict[str, dict]:
    """Returns {user_id: {past_claim_count, accept_claim, manual_review_claim,
    rejected_claim, last_90_days_claim_count, history_flags, history_summary}}.
    Missing file -> empty dict (pipeline treats every user as having no history,
    which is a safe default: it just means no history-derived risk flags fire)."""
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {row["user_id"]: row for row in rows}


def load_evidence_requirements(path: Path) -> List[dict]:
    """Returns list of {requirement_id, claim_object, applies_to, minimum_image_evidence}.
    Missing file -> empty list (evidence-sufficiency falls back to the
    deterministic valid_image baseline only)."""
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def requirements_for_object(all_requirements: List[dict], claim_object: str) -> List[dict]:
    """Rows that apply to this claim_object, plus rows marked 'all'."""
    return [
        r for r in all_requirements
        if r.get("claim_object", "").strip().lower() in (claim_object.strip().lower(), "all")
    ]
