# config.py -- shared settings for Maple Auto Care Desk (everything runs on Ollama, nothing leaves the PC)
import os
from openai import OpenAI

BASE_DIR = os.path.dirname(os.path.abspath(__file__))      # where SOUL.md lives, whatever the working folder is
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")   # local Ollama, no key needed
CHAT_MODEL = "qwen2.5:7b"
EMBED_MODEL = "nomic-embed-text"
TEMPERATURE = 0
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

# ---- paths (relative to the working folder, so the eval harness can run in a sandbox copy) ----
DOCS_DIR = "docs"
INDEX_PATH = "index.json"
DATA_DIR = "data"
SEED_DIR = "data/seed"
PENDING_DIR = "pending"
AUDIT_LOG = "audit.jsonl"
TRACE_PATH = "trace.jsonl"

# ---- block 2: context control ----
TOKEN_BUDGET = 9000          # tokens per request (in + out), reserved BEFORE every model call
MAX_TURNS = 5                # model calls per request; the last turn gets no tools
MAX_TOKENS = 300             # cap on one model reply
MAX_INPUT_CHARS = 1000       # longer user messages are refused
TOOL_RESULT_CLIP = 1200      # tool results are cut to this many characters

# ---- block 4: RAG ----
TOP_K = 3
MIN_SIM = 0.55

# ---- block 7: human gate ----
APPROVAL_TTL_SECONDS = 3600  # a request nobody answers within 1 hour expires
APPROVER = "advisor"
MAX_UPCOMING = 2             # appointments a customer may hold at once (booking.txt)
MAX_BALANCE = 200.0          # unpaid balance above this blocks a booking (payment.txt)

# ---- cost report (cloud comparison) ----
# TODO before you submit: open the vendor's pricing page, check these two prices, and write today's date below.
CLOUD_MODEL = "Claude Haiku 5.5"
PRICE_IN_PER_M = 0.10
PRICE_OUT_PER_M = 0.50
PRICE_CHECKED = "2026-12-02"
HARDWARE = "Dell laptop, Intel i5-12500H, RTX 3050 Laptop GPU, 16 GB RAM, Windows 11"
