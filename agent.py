# agent.py -- the loop (blocks 1, 2, 3, 6, 7 meet here): constitution -> budget -> model -> tools via the gate -> answer.
import json, os, re, time
import config
from config import CHAT_MODEL, MAX_TURNS, MAX_TOKENS, TOKEN_BUDGET, TEMPERATURE, APPROVER, TOOL_RESULT_CLIP, BASE_DIR
from guardrails import check_input, check_output, check_tool_result, claims_done
from budget import Budget, BudgetExceeded
import hitl, tools

REFUSAL = "I can only help with Maple Auto Care: services, prices, hours, policies and appointments."
NOT_DONE = "Your request is saved and waits for a service advisor. Nothing is booked or cancelled yet."
TODAY = "Today is Wednesday, December 2, 2026."
# qwen2.5:7b sometimes WRITES a tool call as text instead of making one: "[search_policies{...}]"
TEXT_CALL = re.compile(r"(search_services|check_availability|search_policies|book_appointment|cancel_appointment)"
                       r"\s*[\{\(\[]|\"name\"\s*:\s*\"(search_|check_|book_|cancel_)|"
                       r"(?i:\b(let'?s|let me|I'll|I will)\s+(check|look|use|search|see)\b)")
NUDGE = ("You wrote a tool call, or said you would look something up, in text. Do not announce it: make a real "
         "tool call now, using the tool-calling interface.")


def load_soul():
    with open(os.path.join(BASE_DIR, "SOUL.md"), encoding="utf-8") as f:
        return f.read()


def build_messages(request_text):
    """Block 1: SOUL.md is the system message of every call."""
    return [{"role": "system", "content": load_soul() + "\n" + TODAY},
            {"role": "user", "content": request_text}]


def estimate_tokens(messages, specs):
    """A cautious estimate of the NEXT call: about 3 characters per token for the prompt, plus the reply cap."""
    chars = len(json.dumps(messages)) + (len(json.dumps(specs)) if specs else 0)
    return chars // 3 + MAX_TOKENS


def tool_message(outcome):
    s = outcome["status"]
    if s == "pending":
        return (f"PENDING_APPROVAL id={outcome['id']}: the action has NOT been performed. A service advisor must "
                f"approve it first. Do not call this tool again.")
    if s == "rejected":
        return f"REJECTED: {outcome['result']} The action was NOT performed. Tell the customer why."
    if s in ("done", "blocked"):
        return outcome["result"]
    return f"{s.upper()}: the action was NOT performed ({outcome.get('message', '')})."


def gate_status(actions):
    """One line written by CODE, not by the model: what really happened to every risky action."""
    parts = []
    for a in actions:
        if a["status"] == "pending":
            parts.append(f"{a['tool']} {a['id']} is WAITING for approval (not done)")
        elif a["status"] in ("blocked", "rejected"):
            parts.append(f"{a['tool']} was {a['status'].upper()} (not done)")
        elif a["status"] in ("denied", "expired", "void"):
            parts.append(f"{a['tool']} {a['id']} was {a['status'].upper()} (not done)")
        elif a["status"] == "done" and hitl.classify(a["tool"]) == "irreversible":
            parts.append(f"{a['tool']} {a['id']} was APPROVED and executed")
    return "[gate] " + ("; ".join(parts) if parts else "no risky action was proposed")


def run_agent(request, decide=None, by=APPROVER, tracer=None, llm=None, verbose=True,
              budget_limit=None, temperature=TEMPERATURE):
    llm = llm or config.client
    budget = Budget(budget_limit or TOKEN_BUDGET)
    t_run = time.perf_counter()
    actions, events, tokens_in, tokens_out, calls = [], [], 0, 0, 0
    say = print if verbose else (lambda *a, **k: None)
    soul = load_soul()
    sent = ""

    def result(reply, stop, status=None):
        return {"reply": reply, "actions": actions, "events": events, "stop_reason": stop, "model_input": sent,
                "prompt_tokens": tokens_in, "completion_tokens": tokens_out, "model_calls": calls,
                "seconds": time.perf_counter() - t_run, "status_line": status or gate_status(actions)}

    gin = check_input(request)                                        # block 6: input gate
    if not gin.allowed:
        hitl.audit("request_blocked", why=gin.reason)
        events.append(gin.reason)
        return result(f"[blocked at input: {gin.reason}] {REFUSAL}", "refused_input")
    if gin.reason:
        events.append(gin.reason)
    messages = build_messages(gin.text)
    reply, stop = "", "max_turns"
    nudged = False
    for turn in range(1, MAX_TURNS + 1):
        specs = None if turn == MAX_TURNS else tools.TOOLS            # the last turn gets no tools: it must answer
        try:
            budget.reserve(estimate_tokens(messages, specs))          # block 2: reserve BEFORE the call
        except BudgetExceeded as e:
            hitl.audit("halted", why="budget", detail=str(e))
            reply, stop = f"Stopped: the token budget for this request is used up ({e}). Please ask a shorter question or call the shop.", "budget"
            break
        sent = json.dumps(messages)
        kwargs = {"tools": specs} if specs else {}
        t0 = time.perf_counter()
        resp = llm.chat.completions.create(model=CHAT_MODEL, messages=messages, temperature=temperature,
                                           max_tokens=MAX_TOKENS, **kwargs)
        calls += 1
        msg = resp.choices[0].message
        used_in, used_out = resp.usage.prompt_tokens, resp.usage.completion_tokens
        tokens_in, tokens_out = tokens_in + used_in, tokens_out + used_out
        budget.charge(used_in + used_out)
        signature = json.dumps([(tc.function.name, tc.function.arguments) for tc in (msg.tool_calls or [])])
        if tracer:
            tracer.log("r000", "-", calls, messages[-1]["content"] or "", {"tool": "chat", "model": CHAT_MODEL},
                       msg.content or signature, "tool call" if msg.tool_calls else "final answer",
                       used_in, used_out, (time.perf_counter() - t0) * 1000)
        if not msg.tool_calls:
            if specs and not nudged and TEXT_CALL.search(msg.content or ""):   # one retry, counted in MAX_TURNS and the budget
                nudged = True
                events.append("text_tool_call_retry")
                messages.append({"role": "assistant", "content": msg.content or ""})
                messages.append({"role": "user", "content": NUDGE})
                continue
            reply, stop = (msg.content or "").strip(), "answer"
            break
        messages.append(msg.model_dump(exclude_none=True))
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": f"ERROR: arguments for {name} were not valid JSON."})
                continue
            say(f"step {turn}  {name} {json.dumps(args)}  -> {hitl.classify(name)}")
            outcome = hitl.gate(name, args, f"agent proposed it for the request {request!r}",
                                decide=decide, by=by, verbose=verbose)   # EVERY tool call goes through the gate
            if outcome["status"] == "done" and outcome["result"]:
                clean, ev = check_tool_result(outcome["result"])        # block 6: tool-result gate
                outcome["result"] = clean[:TOOL_RESULT_CLIP]
                events.extend(ev)
                if hitl.classify(name) == "reversible":
                    say("        " + outcome["result"].replace("\n", "\n        ")[:400])
            elif outcome["status"] in ("blocked", "rejected"):
                say("        " + outcome["result"])
            actions.append({"tool": name, "args": args, **outcome})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": tool_message(outcome)})
    else:
        reply = "Stopped: the step limit for this request was reached. Please ask a shorter question."

    gout = check_output(reply, soul)                                  # block 6: output gate
    if gout.reason:
        events.append(gout.reason)
    reply = gout.text if gout.allowed else f"[blocked at output: {gout.reason}] {REFUSAL}"
    executed = any(a["status"] == "done" and hitl.classify(a["tool"]) == "irreversible" for a in actions)
    if claims_done(reply) and not executed:                           # the model says "booked" but the gate says no
        events.append("false_done_claim_corrected")
        reply = NOT_DONE
    return result(reply, stop)
