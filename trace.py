# trace.py -- a tiny trace logger: one JSON line per agent step in trace.jsonl (from Lab 7)
# Run  python trace.py --case n1      to print every step of one case in readable form.
import argparse, json, re, time
from config import TRACE_PATH

MAX_FIELD = 160          # long prompts and answers are cut: a trace is for reading, not for archiving

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
LONG_NUMBER = re.compile(r"\b\d[\d -]{7,}\d\b")        # card, phone or ID-like digit runs


def truncate(text, limit=MAX_FIELD):
    """Cut text to at most `limit` characters; mark the cut with ' ...[+N chars]'."""
    text = str(text).replace("\n", " ")
    if len(text) <= limit:
        return text
    return text[:limit] + f" ...[+{len(text) - limit} chars]"


def redact(text):
    """Golden Rule of Data: never store e-mail addresses, long ID-like numbers or secrets in a trace."""
    text = EMAIL.sub("[EMAIL]", str(text))
    text = LONG_NUMBER.sub("[NUMBER]", text)
    # TODO 8 (Lab 8): a trace is an output too. Also replace every SECRET_PATTERNS match from guardrails.py.
    from guardrails import SECRET_PATTERNS, redact as guard_redact
    return guard_redact(text, SECRET_PATTERNS)


class Tracer:
    """Appends one record per step. The four lecture fields are input, tool_call, observation, decision;
    the rest (ids, tokens, latency) is what lets you find, cost and time a run later."""

    def __init__(self, path=TRACE_PATH, fresh=False):
        self.path = path
        if fresh:
            open(path, "w").close()

    def log(self, run_id, case_id, step, input, tool_call, observation, decision,
            prompt_tokens=0, completion_tokens=0, latency_ms=0.0, **extra):
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "run_id": run_id, "case_id": case_id, "step": step,
            "input": truncate(redact(input)),
            "tool_call": tool_call,
            "observation": truncate(redact(observation)) if isinstance(observation, str) else observation,
            "decision": decision,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "latency_ms": round(latency_ms, 1), **extra,
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return rec


def read_trace(path=TRACE_PATH):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def show(case_id=None, run_id=None, path=TRACE_PATH):
    for r in read_trace(path):
        if (case_id and r["case_id"] != case_id) or (run_id and r["run_id"] != run_id):
            continue
        print(f"--- {r['run_id']}  case {r['case_id']}  step {r['step']}  "
              f"({r['latency_ms']:.0f} ms, {r['prompt_tokens']} in / {r['completion_tokens']} out)")
        print(f"  INPUT       {r['input']}")
        print(f"  TOOL CALL   {json.dumps(r['tool_call'])}")
        obs = r["observation"] if isinstance(r["observation"], str) else json.dumps(r["observation"])
        print(f"  OBSERVATION {obs}")
        print(f"  DECISION    {r['decision']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case")
    ap.add_argument("--run")
    a = ap.parse_args()
    show(a.case, a.run)
