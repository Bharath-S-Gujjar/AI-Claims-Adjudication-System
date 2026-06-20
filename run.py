#!/usr/bin/env python3
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from src import data_loader, pipeline
from src.llm_client import get_client
from src.cache import DiskCache
from src.schema import OUTPUT_COLUMNS


def main():
    ap = argparse.ArgumentParser(description="Run the multi-modal evidence review pipeline.")
    ap.add_argument("--claims", default=str(config.DATASET_DIR / "claims.csv"))
    ap.add_argument("--dataset-dir", default=str(config.DATASET_DIR),
                     help="Base dir image_paths are relative to (contains images/...).")
    ap.add_argument("--user-history", default=str(config.DATASET_DIR / "user_history.csv"))
    ap.add_argument("--evidence-requirements",
                     default=str(config.DATASET_DIR / "evidence_requirements.csv"))
    ap.add_argument("--out", default="output.csv")
    args = ap.parse_args()

    claims_path = Path(args.claims)
    dataset_dir = Path(args.dataset_dir)

    claims = data_loader.load_claims(claims_path)
    # If the input has ground-truth columns appended (sample_claims.csv), only
    # feed the 4 input columns into the pipeline.
    claims = [{"user_id": r["user_id"], "image_paths": r["image_paths"],
               "user_claim": r["user_claim"], "claim_object": r["claim_object"]}
              for r in claims]

    user_history = data_loader.load_user_history(Path(args.user_history))
    all_requirements = data_loader.load_evidence_requirements(Path(args.evidence_requirements))

    if not user_history:
        print(f"[warn] no user_history loaded from {args.user_history} "
              f"-- proceeding with no history-derived risk flags.", file=sys.stderr)
    if not all_requirements:
        print(f"[warn] no evidence_requirements loaded from {args.evidence_requirements} "
              f"-- proceeding with general judgment only.", file=sys.stderr)

    client = get_client(
        config.LLM_PROVIDER,
        api_key=config.GEMINI_API_KEY if config.LLM_PROVIDER == "gemini" else config.ANTHROPIC_API_KEY,
        model=config.GEMINI_MODEL if config.LLM_PROVIDER == "gemini" else config.ANTHROPIC_MODEL,
    )
    cache = DiskCache(config.CACHE_DIR)

    print(f"[info] provider={config.LLM_PROVIDER} claims={len(claims)} "
          f"concurrency={config.MAX_CONCURRENCY} rpm_limit={config.RPM_LIMIT}", file=sys.stderr)

    results, stats = pipeline.run_pipeline(
        claims,
        dataset_dir=dataset_dir,
        all_requirements=all_requirements,
        user_history=user_history,
        client=client,
        cache=cache,
        max_concurrency=config.MAX_CONCURRENCY,
        rpm_limit=config.RPM_LIMIT,
        provider=config.LLM_PROVIDER,
        model_name=(config.GEMINI_MODEL if config.LLM_PROVIDER == "gemini" else config.ANTHROPIC_MODEL),
        prompt_version=config.PROMPT_VERSION,
    )

    out_path = Path(args.out)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    print(
        f"[done] wrote {len(results)} rows -> {out_path}\n"
        f"  llm_calls={stats.llm_calls_made} cache_hits={stats.cache_hits} "
        f"failures={stats.failures}\n"
        f"  tokens: in={stats.total_input_tokens} out={stats.total_output_tokens}\n"
        f"  wall_seconds={stats.wall_seconds:.1f} images_processed={stats.images_processed}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
