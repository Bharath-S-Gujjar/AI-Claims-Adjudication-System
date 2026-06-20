import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src import evidence_rules, prompt_builder, postprocess
from src.cache import DiskCache
from src.llm_client import BaseLLMClient, LLMError
from src.schema import OUTPUT_COLUMNS, OBJECT_PART, ALL_OBJECT_PARTS


@dataclass
class RunStats:
    claims_processed: int = 0
    images_processed: int = 0
    llm_calls_made: int = 0
    cache_hits: int = 0
    retries: int = 0
    failures: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    wall_seconds: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, **kwargs):
        with self._lock:
            for k, v in kwargs.items():
                setattr(self, k, getattr(self, k) + v)


class RateLimiter:
    """Simple token-bucket limiter so we respect RPM_LIMIT across worker threads."""

    def __init__(self, rpm: int):
        self.min_interval = 60.0 / max(rpm, 1)
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self):
        with self._lock:
            now = time.monotonic()
            wait_for = max(0.0, self._next_allowed - now)
            self._next_allowed = max(now, self._next_allowed) + self.min_interval
        if wait_for > 0:
            time.sleep(wait_for)


def _log_retry(claim_id: str, stats: RunStats):
    def _cb(retry_state):
        stats.add(retries=1)
        exc = retry_state.outcome.exception()
        print(
            f"[retry] claim={claim_id} attempt={retry_state.attempt_number} "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
    return _cb


def _call_with_retry(client: BaseLLMClient, system_prompt, user_prompt, images, stats: RunStats,
                      claim_id: str = "?"):
    @retry(
        # Patient enough to ride out a free-tier per-minute rate-limit window
        # (60s+), since 429s are the most common real-world failure here.
        stop=stop_after_attempt(6),
        wait=wait_exponential(multiplier=2, min=3, max=60),
        retry=retry_if_exception_type(Exception),
        reraise=True,
        before_sleep=_log_retry(claim_id, stats),
    )
    def _do():
        return client.assess(system_prompt, user_prompt, images)

    try:
        return _do()
    except Exception as e:
        stats.add(failures=1)
        print(f"[failed] claim={claim_id} exhausted all retries: {type(e).__name__}: {e}", file=sys.stderr)
        raise


def process_claim(
    claim_row: dict,
    *,
    dataset_dir: Path,
    all_requirements: list,
    user_history: dict,
    client: BaseLLMClient,
    cache: DiskCache,
    rate_limiter: RateLimiter,
    provider: str,
    model_name: str,
    prompt_version: str,
    stats: RunStats,
) -> dict:
    claim_object = claim_row["claim_object"].strip().lower()

    image_entries, valid_image, problems = evidence_rules.load_images(
        dataset_dir, claim_row["image_paths"]
    )
    stats.add(images_processed=len(image_entries))

    req_rows = [
        r for r in all_requirements
        if r.get("claim_object", "").strip().lower() in (claim_object, "all")
    ]
    requirements_text = evidence_rules.format_requirements_text(req_rows)

    history_row = user_history.get(claim_row["user_id"])
    history_flags, history_summary = evidence_rules.history_risk_flags(history_row)

    allowed_parts_text = ", ".join(sorted(OBJECT_PART.get(claim_object, ALL_OBJECT_PARTS)))
    user_prompt = prompt_builder.build_user_prompt(
        claim_object=claim_object,
        user_claim=claim_row["user_claim"],
        requirements_text=requirements_text,
        history_summary=history_summary,
        image_ids=[e["id"] for e in image_entries],
        image_load_problems=problems,
        allowed_object_parts=allowed_parts_text,
    )

    if not valid_image:
        # Don't even call the LLM if there's nothing usable to look at --
        # saves a call on a guaranteed not_enough_information outcome.
        coerced = postprocess.coerce_llm_output(
            {"claim_status": "not_enough_information",
             "evidence_standard_met": False,
             "evidence_standard_met_reason": "No readable images submitted.",
             "claim_status_justification": "No readable images were available to evaluate this claim."},
            claim_object,
        )
        return postprocess.assemble_row(
            claim_row=claim_row, valid_image=False, image_load_problems=problems,
            coerced=coerced, history_flags=history_flags,
        )

    cache_key = cache.key(
        provider=provider, model=model_name, prompt_version=prompt_version,
        user_prompt=user_prompt, image_entries=image_entries,
    )
    cached = cache.get(cache_key)
    if cached is not None:
        stats.add(cache_hits=1)
        raw_json = cached
    else:
        rate_limiter.wait()
        result = _call_with_retry(
            client, prompt_builder.SYSTEM_PROMPT, user_prompt, image_entries, stats,
            claim_id=claim_row.get("user_id", "?"),
        )
        stats.add(
            llm_calls_made=1,
            total_input_tokens=result.input_tokens,
            total_output_tokens=result.output_tokens,
        )
        raw_json = result.raw_json
        cache.set(cache_key, raw_json)

    coerced = postprocess.coerce_llm_output(raw_json, claim_object)
    return postprocess.assemble_row(
        claim_row=claim_row, valid_image=valid_image, image_load_problems=problems,
        coerced=coerced, history_flags=history_flags,
    )


def run_pipeline(
    claims: List[dict],
    *,
    dataset_dir: Path,
    all_requirements: list,
    user_history: dict,
    client: BaseLLMClient,
    cache: DiskCache,
    max_concurrency: int,
    rpm_limit: int,
    provider: str,
    model_name: str,
    prompt_version: str,
) -> tuple[list[dict], RunStats]:
    stats = RunStats()
    rate_limiter = RateLimiter(rpm_limit)
    results = [None] * len(claims)
    start = time.monotonic()

    with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
        futures = {
            pool.submit(
                process_claim, row,
                dataset_dir=dataset_dir, all_requirements=all_requirements,
                user_history=user_history, client=client, cache=cache,
                rate_limiter=rate_limiter, provider=provider, model_name=model_name,
                prompt_version=prompt_version, stats=stats,
            ): i
            for i, row in enumerate(claims)
        }
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                # Never drop a row from output.csv -- emit a safe fallback row.
                row = claims[i]
                print(f"[fallback] claim={row.get('user_id','?')} -> manual_review_required "
                      f"({type(e).__name__}: {e})", file=sys.stderr)
                results[i] = {
                    "user_id": row["user_id"], "image_paths": row["image_paths"],
                    "user_claim": row["user_claim"], "claim_object": row["claim_object"],
                    "evidence_standard_met": "false",
                    "evidence_standard_met_reason": f"Pipeline error: {e}"[:300],
                    "risk_flags": "manual_review_required", "issue_type": "unknown",
                    "object_part": "unknown", "claim_status": "not_enough_information",
                    "claim_status_justification": "Automated review failed; routed to manual review.",
                    "supporting_image_ids": "none", "valid_image": "false", "severity": "unknown",
                }
            stats.add(claims_processed=1)

    stats.wall_seconds = time.monotonic() - start
    assert all(r is not None for r in results)
    assert all(list(r.keys()) == OUTPUT_COLUMNS for r in results)
    return results, stats
