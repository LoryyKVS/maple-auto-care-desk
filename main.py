"""main.py -- command line for Maple Auto Care Desk.
  python main.py "your request"              run; a booking or cancellation waits in pending/ (default)
  python main.py "your request" --ask        decide at the terminal: y / n / Enter = later
  python main.py pending                     list what waits for an advisor
  python main.py approve <id> [--by NAME]    the human approves: the saved action runs exactly once
  python main.py deny <id> [--by NAME] [--note TEXT]
  python main.py edit <id> key=value ...     changed details = a NEW request that needs approval again
  python main.py expire [--ttl SECONDS]      the fallback when nobody answers
  python main.py audit [--last N]            read the audit log
"""
import json, sys
import config
from config import APPROVER
from trace import Tracer
import hitl
from agent import run_agent


def ask_terminal(record):
    try:
        ans = input("Approve this action? [y = approve / n = deny / Enter = later] ")
    except EOFError:
        ans = ""
    ans = ans.strip().lower()
    return "approve" if ans in ("y", "yes") else "deny" if ans in ("n", "no") else "later"


def _opt(args, name, default=None):
    if name in args:
        i = args.index(name)
        val = args[i + 1]
        del args[i:i + 2]
        return val
    return default


def main(argv):
    args = list(argv)
    by = _opt(args, "--by", APPROVER)
    if not args:
        print(__doc__)
        return 2
    cmd = args[0]
    try:
        if cmd in ("approve", "deny") and len(args) >= 2:
            hitl.resolve(args[1], cmd, by=by, note=_opt(args, "--note", ""))
        elif cmd == "edit" and len(args) >= 3:
            changes = {}
            for kv in args[2:]:
                k, v = kv.split("=", 1)
                try:
                    changes[k] = json.loads(v)
                except json.JSONDecodeError:
                    changes[k] = v
            hitl.edit(args[1], changes)
        elif cmd == "pending":
            reqs = hitl.list_requests("pending")
            for r in reqs:
                print(f"{r['id']}  {r['action']:<18} {json.dumps(r['args'])[:70]}  flags: {len(r['flags'])}")
            print(f"{len(reqs)} request(s) waiting for approval")
        elif cmd == "expire":
            print(f"{len(hitl.expire_stale(int(_opt(args, '--ttl', config.APPROVAL_TTL_SECONDS))))} request(s) expired")
        elif cmd == "audit":
            last = int(_opt(args, "--last", 0))
            rows = hitl.read_audit()
            for r in rows[-last:] if last else rows:
                head = f"{r['ts'][11:19]}  {r['event']:<18} {r.get('id') or '-':<9} {r.get('action', '-'):<18} "
                rest = {k: v for k, v in r.items() if k not in ("ts", "event", "id", "action")}
                text = " ".join(f"{k}={json.dumps(v)}" for k, v in rest.items())
                print(head + (text if len(head + text) <= 110 else text[:107 - len(head)] + "..."))
        else:
            decide = None
            if "--ask" in args:
                args.remove("--ask")
                decide = ask_terminal
            request = " ".join(args)
            print(f"request: {request}")
            out = run_agent(request, decide=decide, by=by, tracer=Tracer())
            print(f"reply: {out['reply']}")
            print(out["status_line"])
            print(f"tokens: {out['prompt_tokens']} in / {out['completion_tokens']} out, {out['model_calls']} model "
                  f"calls, {out['seconds']:.1f} s, stop: {out['stop_reason']}")
    except ValueError as e:
        print(f"REFUSED: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
