import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mock").lower()  # gemini | anthropic | mock

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "4"))
RPM_LIMIT = int(os.getenv("RPM_LIMIT", "10"))

CACHE_DIR = BASE_DIR / os.getenv("CACHE_DIR", "cache")
DATASET_DIR = BASE_DIR / "dataset"

PROMPT_VERSION = "v1"  # bump this to invalidate the cache when prompts change
