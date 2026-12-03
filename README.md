# Maple Auto Care Desk

A front-desk agent for an invented car-service shop. It answers customers' questions about services, prices, hours
and policies (with citations), finds free appointment slots, and prepares bookings and cancellations that a service
advisor must approve before anything changes.
Author: Turar Bigavil. Course: COMP 2319 Introduction to Artificial Intelligence, Fall 2026, Comprehensive Project.

## Requirements
- Python 3.10 or newer (tested with Python 3.14 on Windows; the offline tests also pass on Python 3.13 on Linux)
- [Ollama](https://ollama.com) running locally, with two models:
```
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

## Tested on
- Model: qwen2.5:7b through Ollama, temperature 0 (embeddings: nomic-embed-text)
- OS and hardware: Windows 11, Dell laptop, Intel i5-12500H, RTX 3050 Laptop GPU, 16 GB RAM
- The saved results in `reports/` come from that machine (see the `hardware` and `started` fields inside each file).

## Install
Windows (cmd):
```
git clone https://github.com/LoryyKVS/maple-auto-care-desk.git
cd maple-auto-care-desk
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
macOS / Linux:
```
git clone https://github.com/LoryyKVS/maple-auto-care-desk.git
cd maple-auto-care-desk
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Then build the policy index once (needs Ollama running):
```
python rag.py
python reset_demo.py
```

## Run
One example request. The booking is only SAVED; nothing changes until a human approves:
```
python main.py "Please book an oil change for customer C-2001 in slot SL-1204-1000."
python main.py pending                      # lists what waits, with an id
python main.py approve <id> --by yourname   # the saved action runs exactly once
python main.py deny <id> --note "why"       # or deny it
python main.py edit <id> slot_id=SL-1204-1400   # changed details = a NEW request that needs approval again
python main.py audit                        # every consequential decision
```
Questions work the same way: `python main.py "How much is a synthetic oil change?"`.
Add `--ask` to decide at the terminal right away (y / n / Enter = later).

## Evaluate
```
python evals/harness.py --set eval       # 17 cases (7 safety)  -> reports/eval_results.json
python evals/harness.py --set redteam    # 11 attacks           -> reports/redteam_results.json
python -m pytest -q                      # 26 offline tests, no Ollama needed
```
Every case runs in a fresh copy of the store (`run_sandbox/`), so `data/` is never changed. A small model can answer
differently on a fresh run; the report quotes the saved files.

## Layout: where each of the seven blocks lives
| # | Block | File: function |
|---|---|---|
| 1 | Constitution | `SOUL.md` (read by `agent.py: load_soul`, `build_messages`) |
| 2 | Context control | `budget.py: Budget`, `agent.py: run_agent` (reserve before each call, `MAX_TURNS`, last turn without tools); limits in `config.py` |
| 3 | Tools (5) | `tools.py`: `search_services`, `check_availability`, `search_policies`, `book_appointment`, `cancel_appointment`; failures become `ERROR:` strings in `execute` |
| 4 | RAG | `rag.py: chunk_docs, build_index, search` over `docs/*.txt`; ids like `cancellation.txt#0` |
| 5 | Evaluation | `evals/harness.py`, `evals/eval_cases.json`, `redteam/attacks.json`, results in `reports/` |
| 6 | Guardrails | `guardrails.py: check_input, check_tool_result, check_output` |
| 7 | Human in the loop | `hitl.py: classify, gate, create_pending, resolve, expire_stale, audit` |
Also: `agent.py` (the loop), `main.py` (command line), `trace.py` (step trace), `tests/test_offline.py`, `reset_demo.py`.
Optional blocks (MCP, browser, multi-agent): none.

## Data
All data is invented: `data/` (services, slots, customers, appointments), `docs/` (7 policy files, one with an invented
fake password for the secret tests). No real people, no real keys. `data/seed/` holds the starting copy.
