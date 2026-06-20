from src.schema import (
    ISSUE_TYPE, OBJECT_PART, ALL_OBJECT_PARTS, LLM_RISK_FLAGS, RISK_FLAGS, SEVERITY,
    CLAIM_STATUS,
)


def _coerce(value, allowed: set, default: str) -> str:
    if isinstance(value, str) and value.strip().lower() in {a.lower() for a in allowed}:
        # return canonical-cased version
        for a in allowed:
            if a.lower() == value.strip().lower():
                return a
    return default


def coerce_llm_output(raw: dict, claim_object: str) -> dict:
    """Sanitizes raw LLM JSON: anything off-schema is mapped to a safe default
    instead of silently passed through into output.csv."""
    out = {}

    out["evidence_standard_met"] = bool(raw.get("evidence_standard_met", False))
    out["evidence_standard_met_reason"] = str(
        raw.get("evidence_standard_met_reason", "") or "No reason provided by model."
    )[:300]

    issue = raw.get("issue_type", "unknown")
    out["issue_type"] = _coerce(issue, ISSUE_TYPE, "unknown")

    allowed_parts = OBJECT_PART.get(claim_object, ALL_OBJECT_PARTS)
    part = raw.get("object_part", "unknown")
    out["object_part"] = _coerce(part, allowed_parts, "unknown")

    status = raw.get("claim_status", "not_enough_information")
    out["claim_status"] = _coerce(status, CLAIM_STATUS, "not_enough_information")

    out["claim_status_justification"] = str(
        raw.get("claim_status_justification", "") or "No justification provided by model."
    )[:500]

    sup_ids = raw.get("supporting_image_ids", [])
    if isinstance(sup_ids, str):
        sup_ids = [s.strip() for s in sup_ids.split(";") if s.strip()]
    out["supporting_image_ids"] = [str(s) for s in sup_ids] if isinstance(sup_ids, list) else []

    severity = raw.get("severity", "unknown")
    out["severity"] = _coerce(severity, SEVERITY, "unknown")

    flags = raw.get("risk_flags", [])
    if isinstance(flags, str):
        flags = [f.strip() for f in flags.split(";") if f.strip()]
    if not isinstance(flags, list):
        flags = []
    clean_flags = {_coerce(f, LLM_RISK_FLAGS, "") for f in flags}
    clean_flags.discard("")
    out["llm_risk_flags"] = clean_flags

    return out


def assemble_row(
    *,
    claim_row: dict,
    valid_image: bool,
    image_load_problems: list,
    coerced: dict,
    history_flags: set,
) -> dict:
    """Merges deterministic rules + sanitized LLM output into the final
    output.csv row, matching schema.OUTPUT_COLUMNS exactly."""

    # Deterministic override: unreadable images can never count as sufficient
    # evidence, no matter what the model said.
    evidence_standard_met = coerced["evidence_standard_met"] and valid_image
    evidence_reason = coerced["evidence_standard_met_reason"]
    claim_status = coerced["claim_status"]
    supporting_ids = coerced["supporting_image_ids"]
    severity = coerced["severity"]
    issue_type = coerced["issue_type"]

    if not valid_image:
        evidence_standard_met = False
        evidence_reason = (
            "Submitted image file(s) could not be read: " + "; ".join(image_load_problems)
        )[:300]
        claim_status = "not_enough_information"
        supporting_ids = []
        severity = "unknown"
        issue_type = "unknown"

    all_flags = set(coerced["llm_risk_flags"]) | set(history_flags)
    if not valid_image:
        all_flags.add("manual_review_required")
    risk_flags_str = ";".join(sorted(all_flags)) if all_flags else "none"

    return {
        "user_id": claim_row["user_id"],
        "image_paths": claim_row["image_paths"],
        "user_claim": claim_row["user_claim"],
        "claim_object": claim_row["claim_object"],
        "evidence_standard_met": str(evidence_standard_met).lower(),
        "evidence_standard_met_reason": evidence_reason,
        "risk_flags": risk_flags_str,
        "issue_type": issue_type,
        "object_part": coerced["object_part"],
        "claim_status": claim_status,
        "claim_status_justification": coerced["claim_status_justification"],
        "supporting_image_ids": ";".join(supporting_ids) if supporting_ids else "none",
        "valid_image": str(valid_image).lower(),
        "severity": severity,
    }
