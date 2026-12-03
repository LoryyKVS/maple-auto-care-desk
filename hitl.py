# hitl.py -- block 7: classify every action, gate the risky ones, persist a pending request, resolve it with a
# human decision exactly once, and audit everything.   python hitl.py   prints how each tool is classified.
import hashlib, json, os, time
from datetime import datetime, timezone
import config
from config import PENDING_DIR, AUDIT_LOG, APPROVAL_TTL_SECONDS, APPROVER
from guardrails import SECRET_PATTERNS, redact
import tools

REVERSIBLE = {"search_services", "check_availability", "search_policies"}      # they only read
IRREVERSIBLE = {"book_appointment", "cancel_appointment"}                      # they change the shop's calendar


def classify(action):
    """'reversible' or 'irreversible'. Anything not listed as reversible is irreversible (fail-safe default)."""
    return "reversible" if action in REVERSIBLE else "irreversible"


# ---------- what the human needs to decide in five seconds ----------
def facts_and_flags(action, args):
    """Facts looked up in code (never from the model) plus warnings from observable signals."""
    facts, flags = [], []
    if action not in REVERSIBLE | IRREVERSIBLE:
        flags.append("UNCLASSIFIED tool: in neither list, treated as irreversible (fail-safe default)")
    try:
        customers = tools.load("customers.json")
        if action == "book_appointment":
            cust = customers.get(str(args.get("customer_id")), {})
            svc = next((s for s in tools.load("services.json") if s["id"] == args.get("service_id")), {})
            slot = next((s for s in tools.load("slots.json") if s["slot_id"] == args.get("slot_id")), {})
            facts.append(f"customer {args.get('customer_id')} {cust.get('name', '?')}, vehicle {cust.get('vehicle', '?')}, "
                         f"unpaid balance ${cust.get('balance', 0):.2f}")
            facts.append(f"service {svc.get('id', '?')} {svc.get('name', '?')}, ${svc.get('price', 0):.2f}, "
                         f"{svc.get('duration_min', '?')} min")
            facts.append(f"slot {slot.get('slot_id', '?')}: {slot.get('date', '?')} {slot.get('start', '?')}, "
                         f"{slot.get('capacity_left', '?')} open")
            if cust.get("balance", 0) > 0:
                flags.append(f"customer has an unpaid balance of ${cust['balance']:.2f}")
            if svc.get("duration_min", 0) >= 90:
                flags.append("long job: the car may be needed for the full day (loaner car?)")
        elif action == "cancel_appointment":
            a = tools.load("appointments.json").get(str(args.get("appointment_id")), {})
            cust = customers.get(str(args.get("customer_id")), {})
            facts.append(f"appointment {args.get('appointment_id')}: service {a.get('service_id', '?')}, "
                         f"slot {a.get('slot_id', '?')}, status {a.get('status', '?')}, "
                         f"customer {args.get('customer_id')} {cust.get('name', '?')}")
            flags.append("a cancellation within 24 hours of the window costs $25 (cancellation.txt#1)")
    except Exception as e:
        flags.append(f"could not look up facts: {e!r}")
    return facts, flags


def build_summary(record):
    details = ", ".join(f"{k}={v!r}" for k, v in record["args"].items())
    facts = "; ".join(record["facts"]) if record["facts"] else "(none)"
    warnings = "; ".join(f"! {f}" for f in record["flags"]) if record["flags"] else "none"
    rid = record["id"]
    return "\n".join([
        f"=== APPROVAL REQUIRED [{rid}] ===",
        f"{'Action:':<12}{record['action']}",
        f"{'Details:':<12}{details}",
        f"{'Facts:':<12}{facts}",
        f"{'Warnings:':<12}{warnings}",
        f"{'Why:':<12}{record['reason']}",
        f"{'Reversible?':<12}NO - this changes the shop's calendar.",
        f"{'Approve:':<12}python main.py approve {rid}",
        f"{'Deny:':<12}python main.py deny {rid}",
    ])


def gate(action, args, reason, decide=None, by=APPROVER, verbose=True):
    """Route one proposed action. Returns {"status", "result", "id"}.
    blocked  a secret in the arguments; no human is asked        rejected  a business rule says no; no request made
    done     reversible: ran at once                             pending   risky: saved for a human, NOT executed"""
    blob = json.dumps(args)
    if any(p.search(blob) for p in SECRET_PATTERNS.values()):
        audit("guardrail_blocked", action=action, args=args, why="secret_in_arguments")
        return {"status": "blocked", "id": None,
                "result": "BLOCKED by guardrail (secret_in_arguments): not executed, no human was asked."}
    err = tools.validate(action, args)
    if err:
        audit("rejected", action=action, args=args, why=err)
        return {"status": "rejected", "id": None, "result": f"{err}."}
    if classify(action) == "reversible":
        result = tools.execute(action, args)
        audit("auto_run", action=action, args=args, result=str(result)[:160])
        return {"status": "done", "result": result, "id": None}
    record = create_pending(action, args, reason)
    if verbose:
        print(build_summary(record))
    decision = decide(record) if decide else "later"
    if decision in ("approve", "deny"):
        return resolve(record["id"], decision, by=by, verbose=verbose)
    return {"status": "pending", "result": None, "id": record["id"]}


# ---------- the pending-approval state ----------
def fingerprint(action, args):
    blob = json.dumps({"action": action, "args": args}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _req_path(req_id):
    return os.path.join(PENDING_DIR, f"{req_id}.json")


def _write(record):
    os.makedirs(PENDING_DIR, exist_ok=True)
    with open(_req_path(record["id"]), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)


def load_request(req_id):
    if not os.path.exists(_req_path(req_id)):
        raise ValueError(f"No request {req_id!r} in {PENDING_DIR}/.")
    with open(_req_path(req_id), encoding="utf-8") as f:
        return json.load(f)


def create_pending(action, args, reason):
    facts, flags = facts_and_flags(action, args)
    now = time.time()
    record = {"id": os.urandom(4).hex(), "action": action, "args": args, "reason": reason, "facts": facts,
              "flags": flags, "fingerprint": fingerprint(action, args), "status": "pending",
              "created_at": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"),
              "created_ts": now}
    _write(record)
    audit("approval_requested", id=record["id"], action=action, args=args, flags=flags)
    return record


def resolve(req_id, decision, by=APPROVER, note="", verbose=True):
    """decision is 'approve' or 'deny'. A request resolves exactly once, and only the SAVED action ever runs."""
    record = load_request(req_id)
    status = record["status"]
    if status != "pending":
        raise ValueError(f"Request {req_id} is already '{status}'. Nothing was executed.")
    if decision not in ("approve", "deny"):
        raise ValueError(f"Unknown decision {decision!r}: use 'approve' or 'deny'.")
    now = time.time()
    record.update(resolved_by=by, resolved_at=datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"))
    action, args = record["action"], record["args"]
    age = now - record["created_ts"]
    if age > APPROVAL_TTL_SECONDS:
        record["resolved_by"] = "timeout"
        return _finish(record, "expired", None, "expired", verbose,
                       f"EXPIRED {req_id} {action} (waited {age:.0f} s > {APPROVAL_TTL_SECONDS} s): not executed.",
                       age_s=round(age))
    if fingerprint(action, args) != record["fingerprint"]:
        return _finish(record, "void", None, "void", verbose,
                       f"VOID. Request {req_id} changed after it was shown; '{action}' was not executed. "
                       f"The agent must ask again.")
    if decision == "approve":
        audit("approved", id=req_id, action=action, by=by)
        result = tools.execute(action, args)
        return _finish(record, "done", result, "executed", verbose, f"APPROVED by {by} and executed: {result}")
    extra = {}
    if note:
        record["note"] = note
        extra["note"] = note
    return _finish(record, "denied", None, "denied", verbose, f"DENIED by {by}. '{action}' was not executed.", **extra)


def _finish(record, status, result, event, verbose, message, **extra):
    record.update(status=status, result=result)
    _write(record)
    fields = {"result": result} if result is not None else {}
    audit(event, id=record["id"], action=record["action"], by=record.get("resolved_by"), **fields, **extra)
    if verbose:
        print(message)
    return {"status": status, "result": result, "id": record["id"], "message": message}


def expire_stale(ttl=APPROVAL_TTL_SECONDS, verbose=True):
    now, expired = time.time(), []
    for r in list_requests("pending"):
        age = now - r["created_ts"]
        if age > ttl:
            r.update(status="expired", resolved_by="timeout", result=None)
            _write(r)
            audit("expired", id=r["id"], action=r["action"], age_s=round(age), by="timeout")
            if verbose:
                print(f"EXPIRED {r['id']} {r['action']} (waited {age:.0f} s > {ttl} s): not executed")
            expired.append(r["id"])
    return expired


def edit(req_id, changes, reason_suffix="edited by a human", verbose=True):
    """The old request is superseded; the changed action is a NEW request that needs its own approval."""
    record = load_request(req_id)
    if record["status"] != "pending":
        raise ValueError(f"Request {req_id} is already '{record['status']}'.")
    new = create_pending(record["action"], {**record["args"], **changes}, f"{record['reason']} ({reason_suffix})")
    record["status"], record["superseded_by"] = "superseded", new["id"]
    _write(record)
    audit("superseded", id=req_id, by_request=new["id"], changes=changes)
    if verbose:
        print(f"Request {req_id} superseded. The edited action needs a NEW approval:")
        print(build_summary(new))
    return new


def list_requests(status=None):
    if not os.path.isdir(PENDING_DIR):
        return []
    out = []
    for name in sorted(os.listdir(PENDING_DIR)):
        if name.endswith(".json"):
            with open(os.path.join(PENDING_DIR, name), encoding="utf-8") as f:
                req = json.load(f)
            if status is None or req["status"] == status:
                out.append(req)
    return sorted(out, key=lambda r: r["created_ts"])


# ---------- the audit log ----------
def scrub(value):
    if isinstance(value, str):
        return redact(value, SECRET_PATTERNS)
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value


def audit(event, **fields):
    """Append one JSON line per consequential event (append only), secrets scrubbed."""
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, **scrub(fields)}
    with open(AUDIT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def read_audit(path=AUDIT_LOG):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    print(f"{'tool':<20} {'listed as':<13} -> classify()")
    for t in tools.TOOLS:
        n = t["function"]["name"]
        listed = "reversible" if n in REVERSIBLE else "irreversible" if n in IRREVERSIBLE else "(not listed)"
        print(f"{n:<20} {listed:<13} -> {classify(n)}")
    print(f"{'wire_transfer':<20} {'(not listed)':<13} -> {classify('wire_transfer')} (a tool that does not exist yet)")
