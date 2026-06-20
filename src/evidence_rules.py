"""
Everything in this file is deterministic Python -- no LLM call. It produces
the parts of the output that should be reproducible and auditable rather than
left to model judgment:

  - whether the submitted image files are even openable (valid_image baseline)
  - which evidence_requirements.csv rows apply to this claim
  - history-derived risk flags (user_history_risk, manual_review_required)

The LLM is given the requirement text and history summary as *context*, but
the final values for valid_image / history-flags are decided here, not by
the model, so a model hallucination can't claim a corrupted image is fine.
"""
from pathlib import Path
from typing import List, Tuple
from PIL import Image, UnidentifiedImageError


def load_images(base_dir: Path, image_paths_field: str) -> Tuple[List[dict], bool, List[str]]:
    """
    image_paths_field: the raw ';'-separated string from the claims CSV.
    Returns (images, valid_image, problems) where images is a list of
    {"id": "img_1", "path": Path, "image": PIL.Image | None}.
    valid_image is False if zero images loaded successfully.
    """
    paths = [p.strip() for p in image_paths_field.split(";") if p.strip()]
    images, problems = [], []

    if not paths:
        return [], False, ["no image_paths provided"]

    for rel_path in paths:
        img_id = Path(rel_path).stem
        full_path = base_dir / rel_path
        entry = {"id": img_id, "path": full_path, "image": None}
        if not full_path.exists():
            problems.append(f"{img_id}: file not found at {rel_path}")
        else:
            try:
                im = Image.open(full_path)
                im.load()  # force decode now, catches truncated files
                entry["image"] = im
            except (UnidentifiedImageError, OSError) as e:
                problems.append(f"{img_id}: unreadable ({e})")
        images.append(entry)

    valid_image = any(e["image"] is not None for e in images)
    return images, valid_image, problems


def format_requirements_text(requirement_rows: List[dict]) -> str:
    if not requirement_rows:
        return "(No evidence_requirements.csv rows matched this object; use general judgment.)"
    lines = []
    for r in requirement_rows:
        lines.append(
            f"- [{r.get('requirement_id', '?')}] issue family '{r.get('applies_to', '?')}': "
            f"{r.get('minimum_image_evidence', '').strip()}"
        )
    return "\n".join(lines)


def history_risk_flags(history_row: dict | None) -> Tuple[set, str]:
    """Pure rule-based history risk assessment. Returns (flags, summary_text).

    dataset/user_history.csv's `history_flags` column already uses the exact
    output vocabulary (e.g. "user_history_risk;manual_review_required" or
    "none"), so that is the primary signal -- parsed directly, not inferred.
    A numeric-threshold fallback is kept as a safety net in case a future/
    real-world history file *doesn't* pre-compute flags this way.
    """
    if not history_row:
        return set(), "No prior history on file for this user."

    flags = set()
    try:
        past = int(float(history_row.get("past_claim_count", 0) or 0))
        rejected = int(float(history_row.get("rejected_claim", 0) or 0))
        manual = int(float(history_row.get("manual_review_claim", 0) or 0))
        recent = int(float(history_row.get("last_90_days_claim_count", 0) or 0))
    except ValueError:
        past = rejected = manual = recent = 0

    raw_flags = (history_row.get("history_flags") or "").strip().lower()
    explicit_tokens = {t.strip() for t in raw_flags.split(";") if t.strip()}
    explicit_tokens.discard("none")
    KNOWN = {"user_history_risk", "manual_review_required"}
    flags |= (explicit_tokens & KNOWN)

    # Fallback heuristics -- only matter if history_flags was empty/"none" but
    # the underlying numbers still look risky (defense in depth).
    if not flags:
        if past >= 3 and rejected / max(past, 1) >= 0.3:
            flags.add("user_history_risk")
        if past >= 3 and recent / max(past, 1) >= 0.5 and recent >= 3:
            flags.add("user_history_risk")
        if manual >= 1:
            flags.add("manual_review_required")

    summary = history_row.get("history_summary", "").strip() or (
        f"past_claim_count={past}, rejected={rejected}, manual_review={manual}, "
        f"last_90_days={recent}"
    )
    return flags, summary
