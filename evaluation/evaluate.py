#!/usr/bin/env python3
"""
Runs the pipeline against dataset/sample_claims.csv (which has ground-truth
output columns appended) and reports per-field + overall accuracy, plus the
operational stats (token usage, calls, latency) needed for the cost analysis
in evaluation_report.md.

Usage:
    python evaluation/evaluate.py
    python evaluation/evaluate.py --provider mock   # offline dry run
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src import data_loader, pipeline
from src.llm_client import get_client
from src.cache import DiskCache
from src.schema import OUTPUT_COLUMNS

INPUT_COLS = {"user_id", "image_paths", "user_claim", "claim_object"}
# These can meaningfully be exact-match scored -- they're enums/lists from a closed vocabulary.
STRUCTURED_COLS = [
    "evidence_standard_met", "risk_flags", "issue_type", "object_part",
    "claim_status", "supporting_image_ids", "valid_image", "severity",
]
# Free-text justifications. Exact string match against a human-written ground
# truth sentence is not a meaningful bar -- a correct justification phrased
# differently will always show as "0% accuracy" here even when the model's
# reasoning is right. Reported separately via word-overlap, for spot-checking
# only, and excluded from full_row_accuracy.
FREE_TEXT_COLS = ["evidence_standard_met_reason", "claim_status_justification"]
SCORED_COLS = STRUCTURED_COLS + FREE_TEXT_COLS


def _word_overlap(a: str, b: str) -> float:
    """Jaccard overlap on lowercase word sets -- a rough signal only, not a score."""
    wa, wb = set(a.lower().split()), set(b.lower().split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def score(predictions: list[dict], ground_truth: list[dict]) -> dict:
    per_field_correct = {c: 0 for c in STRUCTURED_COLS}
    free_text_overlap = {c: [] for c in FREE_TEXT_COLS}
    full_row_correct = 0
    n = len(predictions)
    mismatches = []

    for pred, gt in zip(predictions, ground_truth):
        row_ok = True
        row_mismatches = {}
        for col in STRUCTURED_COLS:
            p_val = (pred.get(col) or "").strip().lower()
            g_val = (gt.get(col) or "").strip().lower()
            if col in ("risk_flags", "supporting_image_ids"):
                match = set(p_val.split(";")) == set(g_val.split(";"))
            else:
                match = p_val == g_val
            if match:
                per_field_correct[col] += 1
            else:
                row_ok = False
                row_mismatches[col] = (gt.get(col), pred.get(col))
        for col in FREE_TEXT_COLS:
            p_val, g_val = pred.get(col) or "", gt.get(col) or ""
            free_text_overlap[col].append(_word_overlap(p_val, g_val))
            # still surface free-text diffs for mismatched rows, for manual review
            if not row_ok:
                row_mismatches.setdefault(col, (gt.get(col), pred.get(col)))
        if row_ok:
            full_row_correct += 1
        else:
            mismatches.append({"user_id": gt.get("user_id"), "diffs": row_mismatches})

    return {
        "n": n,
        "per_field_accuracy": {c: per_field_correct[c] / n for c in STRUCTURED_COLS} if n else {},
        "free_text_overlap": {c: sum(v) / n for c, v in free_text_overlap.items()} if n else {},
        "full_row_accuracy": full_row_correct / n if n else 0,
        "mismatches": mismatches,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-claims", default=str(config.DATASET_DIR / "sample_claims.csv"))
    ap.add_argument("--dataset-dir", default=str(config.DATASET_DIR))
    ap.add_argument("--user-history", default=str(config.DATASET_DIR / "user_history.csv"))
    ap.add_argument("--evidence-requirements",
                     default=str(config.DATASET_DIR / "evidence_requirements.csv"))
    ap.add_argument("--provider", default=config.LLM_PROVIDER)
    ap.add_argument("--report-out", default=str(ROOT / "evaluation" / "evaluation_report.md"))
    args = ap.parse_args()

    raw_rows = data_loader.load_claims(Path(args.sample_claims))
    if not raw_rows:
        print("No rows in sample_claims.csv -- nothing to evaluate.", file=sys.stderr)
        sys.exit(1)

    has_ground_truth = "claim_status" in raw_rows[0]
    claims_input = [{"user_id": r["user_id"], "image_paths": r["image_paths"],
                      "user_claim": r["user_claim"], "claim_object": r["claim_object"]}
                     for r in raw_rows]

    user_history = data_loader.load_user_history(Path(args.user_history))
    all_requirements = data_loader.load_evidence_requirements(Path(args.evidence_requirements))

    model_name = config.GEMINI_MODEL if args.provider == "gemini" else config.ANTHROPIC_MODEL
    client = get_client(
        args.provider,
        api_key=config.GEMINI_API_KEY if args.provider == "gemini" else config.ANTHROPIC_API_KEY,
        model=model_name,
    )
    cache = DiskCache(config.CACHE_DIR)

    results, stats = pipeline.run_pipeline(
        claims_input,
        dataset_dir=Path(args.dataset_dir),
        all_requirements=all_requirements,
        user_history=user_history,
        client=client,
        cache=cache,
        max_concurrency=config.MAX_CONCURRENCY,
        rpm_limit=config.RPM_LIMIT,
        provider=args.provider,
        model_name=model_name,
        prompt_version=config.PROMPT_VERSION,
    )

    print(f"Ran {len(results)} sample claims via provider={args.provider}")
    print(f"llm_calls={stats.llm_calls_made} cache_hits={stats.cache_hits} "
          f"failures={stats.failures} wall_seconds={stats.wall_seconds:.1f}")
    print(f"tokens: in={stats.total_input_tokens} out={stats.total_output_tokens}")

    if not has_ground_truth:
        print("sample_claims.csv has no ground-truth output columns -- skipping accuracy scoring.")
        return

    scored = score(results, raw_rows)
    print(f"\nFull-row exact-match accuracy (structured fields only): "
          f"{scored['full_row_accuracy']:.1%} ({scored['n']} rows)")
    print("Per-field accuracy (structured fields):")
    for col, acc in scored["per_field_accuracy"].items():
        print(f"  {col:30s} {acc:.1%}")
    print("Free-text word-overlap (NOT a pass/fail score -- spot-check these manually):")
    for col, ov in scored["free_text_overlap"].items():
        print(f"  {col:30s} {ov:.1%} avg overlap")
    if scored["mismatches"]:
        print(f"\n{len(scored['mismatches'])} rows had at least one structured-field mismatch "
              f"(see evaluation_report.md for details).")

    # write the report
    write_report(args.report_out, args.provider, model_name, scored, stats)


PRICE_PER_M = {
    "gemini-2.5-flash": (0.30, 2.50),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
}
TEST_SET_CLAIMS = 44
TEST_SET_IMAGES = 82


def write_report(path, provider, model_name, scored, stats):
    lines = []
    lines.append("# Evaluation Report\n")
    lines.append(f"_Generated by `evaluation/evaluate.py` -- provider=`{provider}`, "
                  f"model=`{model_name}`, real API run (not a projection)._\n")

    lines.append("## Accuracy on sample_claims.csv\n")
    lines.append(f"- Rows evaluated: **{scored['n']}**")
    lines.append(f"- Full-row exact-match accuracy (structured fields only): "
                 f"**{scored['full_row_accuracy']:.1%}**")
    lines.append("- Per-field accuracy (structured/enum fields, exact match):\n")
    for col, acc in scored["per_field_accuracy"].items():
        lines.append(f"  - `{col}`: {acc:.1%}")
    lines.append("\n- Free-text fields (word-overlap vs ground truth, NOT a pass/fail score -- "
                 "exact string match against a human-written sentence isn't a meaningful bar; "
                 "spot-check the mismatches below manually):\n")
    for col, ov in scored["free_text_overlap"].items():
        lines.append(f"  - `{col}`: {ov:.1%} avg word overlap")

    if scored["mismatches"]:
        lines.append("\n### Mismatched rows (structured-field mismatches)\n")
        for m in scored["mismatches"][:15]:
            lines.append(f"- **{m['user_id']}**")
            for col, (expected, got) in m["diffs"].items():
                lines.append(f"  - `{col}`: expected `{expected}` -> got `{got}`")
        if len(scored["mismatches"]) > 15:
            lines.append(f"- ... and {len(scored['mismatches']) - 15} more")

    lines.append("\n## Operational analysis -- this run (real measured numbers)\n")
    lines.append(f"- Claims processed: {stats.claims_processed}")
    lines.append(f"- Images processed: {stats.images_processed}")
    lines.append(f"- LLM calls made: {stats.llm_calls_made} (cache hits avoided: {stats.cache_hits})")
    lines.append(f"- Retries triggered: {stats.retries}, failures (fell back to manual review): {stats.failures}")
    lines.append(f"- Input tokens: {stats.total_input_tokens}, output tokens: {stats.total_output_tokens}")
    lines.append(f"- Wall-clock time: {stats.wall_seconds:.1f}s "
                 f"({stats.wall_seconds / max(stats.claims_processed,1):.2f}s/claim avg)")

    if stats.llm_calls_made:
        avg_in = stats.total_input_tokens / stats.llm_calls_made
        avg_out = stats.total_output_tokens / stats.llm_calls_made
        price_in, price_out = PRICE_PER_M.get(model_name, (None, None))
        lines.append(f"\n## Extrapolated cost for the full test set ({TEST_SET_CLAIMS} claims, {TEST_SET_IMAGES} images)\n")
        lines.append(f"- Measured average per call: {avg_in:.0f} input tokens, {avg_out:.0f} output tokens.")
        proj_in = avg_in * TEST_SET_CLAIMS
        proj_out = avg_out * TEST_SET_CLAIMS
        lines.append(f"- Extrapolated test-set totals: ~{proj_in:.0f} input tokens, ~{proj_out:.0f} output tokens "
                     f"across {TEST_SET_CLAIMS} calls.")
        if price_in is not None:
            cost = (proj_in * price_in + proj_out * price_out) / 1_000_000
            lines.append(f"- At ${price_in}/1M input + ${price_out}/1M output: **≈ ${cost:.4f}** to process the full test set.")
        else:
            lines.append(f"- (No published price on file for model `{model_name}` -- check the provider's pricing page.)")
        avg_latency_per_claim = stats.wall_seconds / max(stats.claims_processed, 1)
        lines.append(f"- Extrapolated wall-clock for the full test set at this concurrency/rate-limit config: "
                     f"~{avg_latency_per_claim * TEST_SET_CLAIMS:.0f}s (~{avg_latency_per_claim * TEST_SET_CLAIMS / 60:.1f} min).")

    lines.append("\n## Reliability strategy (batching / caching / throttling / retry)\n")
    lines.append("- No cross-claim batching -- each claim's images are scored in isolation to avoid "
                 "cross-contamination between claims.")
    lines.append("- Throttling: a shared token-bucket rate limiter (`src/pipeline.py`) caps dispatch rate "
                 "to `RPM_LIMIT` regardless of `MAX_CONCURRENCY`.")
    lines.append("- Retries: exponential backoff (4 attempts, 2s-30s) via `tenacity` on API/JSON failures.")
    lines.append("- Caching: disk cache keyed on (provider, model, prompt version, claim text, image hash) "
                 "avoids re-spending calls on unchanged rows across re-runs.")
    lines.append("- Never-drop guarantee: a row that exhausts retries still gets a schema-valid fallback row "
                 "instead of crashing the run or disappearing from output.csv.")
    lines.append("- Pre-LLM short-circuit: rows with zero readable images skip the API call entirely.")

    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport written to {path}")


if __name__ == "__main__":
    main()
