"""Central settings: paths, models, thresholds and collection limits."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def env(name):
    """Read a required secret from the environment, raising if it is missing."""
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"missing environment variable: {name}")
    return value


DATA_DIR = ROOT / "data"
SQLITE_PATH = DATA_DIR / "agent.db"
CHROMA_DIR = DATA_DIR / "chroma"

COMPANY = "NVIDIA"
TICKER = "NVDA"
SEC_CIK = "0001045810"
COMPANY_OVERVIEW_FALLBACK = {"industry": "Semiconductors", "sector": "Technology"}

# company names that are also common English words, matched case-sensitively so
# the company is tagged but the word is not; independent of which competitors the
# agent picks
CASE_SENSITIVE_TAGS = {"Intel", "Arm"}

COLLECT = True
REQUEST_TIMEOUT = 30  # seconds, for every collector HTTP request

NEWSAPI_URL = "https://newsapi.org/v2/everything"
NEWSAPI_LANGUAGE = "en"
NEWSAPI_PAGE_SIZE = 100

FINNHUB_URL = "https://finnhub.io/api/v1/company-news"
FINNHUB_LOOKBACK_DAYS = 30

SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
SEC_FILING_COUNTS = {"10-K": 1, "10-Q": 1, "8-K": 5}

BLUESKY_SEARCH_URL = "https://api.bsky.app/xrpc/app.bsky.feed.searchPosts"
BLUESKY_LIMIT = 100  # the endpoint's per-query page cap

NON_ARTICLE_HOSTS = {
    "pypi.org", "pypi.python.org", "files.pythonhosted.org",
    "github.com", "raw.githubusercontent.com",
    "readthedocs.io", "readthedocs.org",
    "huggingface.co", "drivers.softpedia.com",
}
ALLOWED_LANGUAGES = {"en"}
MIN_CHARS_FOR_LANGUAGE = 20

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
CHUNK_TOKENS = 510
CHUNK_OVERLAP_TOKENS = 64

SENTIMENT_MODEL = "ProsusAI/finbert"

CHUNKS_PER_QUERY = 3
MAX_QUERIES_PER_DIMENSION = 4
RRF_K = 60
RETRIEVAL_WEIGHTS = [0.5, 0.5]

LLM_MODEL = "Qwen/Qwen3-8B"
LLM_MAX_NEW_TOKENS = 1024
LLM_DO_SAMPLE = False

MAX_RECOMMENDATIONS = 3
RETRY_LIMIT = 1  # the re-plan and revise loops each retry at most this many times
