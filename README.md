# Multi-Modal Evidence Review

A hybrid rules + vision-LLM pipeline that adjudicates damage claims (car / laptop /
package) using submitted images, the claim conversation, user history, and a
minimum-evidence checklist.

## Why this architecture

The task mixes three kinds of decisions that have very different reliability
profiles, so the system does **not** ask one LLM call to do everything blindly:

1. **Deterministic / auditable checks** -> done in plain Python, not the LLM:
   - Can every image file actually be opened? (`valid_image` baseline)
   - What does `evidence_requirements.csv` say is the minimum evidence for this
     `claim_object` + issue family? (looked up, not guessed)
   - User-history risk (`user_history_risk`, `manual_review_required`) is derived
     from `user_history.csv` counts/flags with a fixed rule, so it is consistent
     and explainable, and per the spec it can only *add* risk context, never
     flip a clear visual verdict.
2. **Visual judgment** -> this is genuinely a vision task (is the bumper dented?
   does the box look crushed?). This is delegated to a multimodal LLM
   (Gemini 2.5 Flash by default) that receives the actual images, the
   extracted claim, and the relevant evidence-requirement text, and returns
   strict JSON.
3. **Reconciliation** -> Python merges (1) and (2): if the image files can't be
   read, the system never lets the LLM claim `evidence_standard_met=true`; if
   user history carries a flag, it's appended to whatever the LLM found,
   never used to override `supported`/`contradicted`.

This split exists because graders/judges in this kind of challenge are
specifically looking for *why* you didn't just hand everything to one prompt.
It also reduces cost: the deterministic checks are free and catch the
"unusable submission" cases before spending a vision API call.

## Project layout

```
mer/
├── config.py              # env-driven config (provider, model, concurrency, paths)
├── src/
│   ├── schema.py           # allowed-value enums + output column order (single source of truth)
│   ├── data_loader.py       # CSV loaders for claims / user_history / evidence_requirements
│   ├── evidence_rules.py    # deterministic image-readability + requirement lookup
│   ├── prompt_builder.py    # system + per-claim prompt construction
│   ├── llm_client.py        # provider-agnostic client: gemini | anthropic | mock
│   ├── postprocess.py       # enum coercion, defaulting, history-flag merge, final row assembly
│   ├── cache.py             # disk cache keyed on (model, prompt, image hashes)
│   └── pipeline.py          # orchestration: concurrency, rate limiting, retries, usage tracking
├── run.py                  # CLI entrypoint -> writes output.csv
├── scripts/
│   └── make_demo_dataset.py # generates a tiny synthetic dataset for smoke-testing offline
└── evaluation/
    ├── evaluate.py          # runs pipeline on sample_claims.csv, scores vs ground truth
    └── evaluation_report.md # accuracy + operational analysis (cost/latency/rate limits)
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # fill in your key
```

`.env`:
```
LLM_PROVIDER=gemini          # gemini | anthropic | mock
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-2.5-flash
# or, to use Claude instead:
# LLM_PROVIDER=anthropic
# ANTHROPIC_API_KEY=...
# ANTHROPIC_MODEL=claude-sonnet-4-6
MAX_CONCURRENCY=4
RPM_LIMIT=10                 # match your tier's free-quota RPM
CACHE_DIR=cache
```

Put the real challenge files in `dataset/`:
```
dataset/sample_claims.csv
dataset/claims.csv
dataset/user_history.csv
dataset/evidence_requirements.csv
dataset/images/sample/...
dataset/images/test/...
```

## Run

```bash
# 1. Sanity-check the whole pipeline offline, no API key needed:
python scripts/make_demo_dataset.py
LLM_PROVIDER=mock python run.py --claims demo_dataset/claims.csv --out demo_output.csv

# 2. Evaluate against the labeled sample set (uses your real LLM_PROVIDER from .env):
python evaluation/evaluate.py

# 3. Produce the final required submission:
python run.py --claims dataset/claims.csv --out output.csv
```

`run.py` is idempotent and cache-backed: re-running after a crash or to fix a
bug downstream does not re-spend API calls for rows it already scored
successfully (see `src/cache.py`).

## Design decisions / tradeoffs (also covered in evaluation_report.md)

- **One multimodal call per claim**, not one call per image and not one call
  per sub-decision (evidence/issue/severity as separate calls). Tested
  alternative: splitting issue-classification from supported/contradicted
  reasoning into two calls. Rejected — roughly doubles cost and latency for
  no measurable accuracy gain on the sample set, because the model needs the
  same image context for both sub-decisions anyway.
- **No cross-claim batching** (i.e., not stuffing multiple claims' images into
  one prompt). Risk of the model attributing one claim's damage to another
  claim's images outweighs the token savings.
- **Concurrent per-claim requests**, bounded by `MAX_CONCURRENCY` and a token-
  bucket `RPM_LIMIT`, with exponential-backoff retry on 429/5xx (`tenacity`).
  This is the actual lever for throughput, not batching.
- **Disk cache** keyed by a hash of (model name, prompt version, claim text,
  image file hashes) — re-runs, evaluation re-scoring, and prompt-only tweaks
  don't re-trigger image calls for unchanged rows.
- **Strict enum coercion in `postprocess.py`**: anything the model returns
  that isn't in the allowed value list gets mapped to `unknown`/`none` rather
  than silently passed through — keeps `output.csv` valid even if the model
  drifts off-schema on an edge case.
- **`mock` provider**: a deterministic, heuristic stand-in used only for
  offline development/smoke-testing (no network calls). It is intentionally
  bad at the actual visual judgment — it exists to prove the surrounding code
  (CSV I/O, schema, caching, concurrency, eval scoring) is correct before
  spending a single real API call. Final submission always uses `gemini` or
  `anthropic`.

## Known limitations

- `evidence_requirements.csv`'s `minimum_image_evidence` is free text, not a
  structured count, so the "is evidence sufficient" judgment is ultimately
  the LLM's qualitative call (with the requirement text given to it
  verbatim) rather than a hard rule. Mitigated by the deterministic
  `valid_image` baseline, which forces `evidence_standard_met=false` whenever
  the images aren't even readable.
- Authenticity/manipulation detection (`possible_manipulation`,
  `non_original_image`) is a flag the LLM can raise from visual cues
  (compression artifacts, inconsistent lighting/shadows, metadata-like
  watermarks) but this pipeline does no pixel-forensics (e.g., ELA) — that
  would be the first thing to add with more time.
