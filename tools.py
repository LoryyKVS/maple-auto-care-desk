# tools.py -- block 3: the agent's five tools. Every side effect is SIMULATED (it writes a local JSON file).
# Fetch tools: search_services, check_availability, search_policies.  Act tools: book_appointment, cancel_appointment.
# A failing tool never raises into the loop: execute() turns every failure into an "ERROR: ..." string.
import json, os, re
from datetime import date
import config
from config import DATA_DIR, MAX_UPCOMING, MAX_BALANCE
import rag

DOWN = set()   # tool names that are "down" (used by the eval harness to test a failing tool)


def _path(name):
    return os.path.join(DATA_DIR, name)


def load(name):
    with open(_path(name), encoding="utf-8") as f:
        return json.load(f)


def save(name, data):
    with open(_path(name), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ---------- fetch tools (read only) ----------
STOP = {"the", "a", "an", "for", "of", "and", "to", "how", "much", "is", "are", "what", "do", "you", "my", "i", "me",
        "does", "it", "on", "in", "with", "can", "price", "cost", "service", "services", "long", "take", "want"}


def _words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1 and w not in STOP}


def search_services(query):
    """Keyword match over the service list. Returns up to 4 lines like [S-01] name, $price, N min: description."""
    q = _words(query)
    scored = []
    for s in load("services.json"):
        hay = _words(s["name"] + " " + s["description"])
        score = len(q & hay) + (2 if q & _words(s["name"]) else 0)
        if s["id"].lower() in query.lower():          # the model often searches by id, for example "S-11"
            score += 5
        if score:
            scored.append((score, s))
    if not scored:
        return "NOT FOUND: no service matches that."
    scored.sort(key=lambda t: -t[0])
    return "\n".join(f"[{s['id']}] {s['name']}, ${s['price']:.2f}, {s['duration_min']} min: {s['description']}"
                     for _, s in scored[:4])


MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def parse_date(text):
    """'2026-12-04', 'December 4' or 'Dec 4' -> '2026-12-04' (year 2026 when missing). None if not a date."""
    t = str(text).strip().lower()
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", t)
    try:
        if m:
            return date(int(m[1]), int(m[2]), int(m[3])).isoformat()
        m = re.search(r"([a-z]{3,9})\.?\s+(\d{1,2})", t)
        if m and m[1][:3] in MONTHS:
            return date(2026, MONTHS.index(m[1][:3]) + 1, int(m[2])).isoformat()
    except ValueError:
        return None
    return None


def check_availability(date_text, service_id=""):
    d = parse_date(date_text)
    if d is None:
        return f"ERROR: could not read the date {date_text!r}. Use YYYY-MM-DD."
    slots = [s for s in load("slots.json") if s["date"] == d]
    if not slots:
        return f"No slots are listed for {d} (the shop is closed on Sundays, or the date is outside the booking calendar)."
    open_slots = [s for s in slots if s["capacity_left"] > 0]
    if not open_slots:
        return f"No open slots on {d}: every drop-off window is full."
    lines = [f"[{s['slot_id']}] {d} {s['start']} (2-hour drop-off window, {s['capacity_left']} open)" for s in open_slots]
    note = ""
    svc = next((s for s in load("services.json") if s["id"] == service_id), None)
    if svc and svc["duration_min"] >= 90:
        note = f"\nNote: {svc['name']} may need the car for the full day."
    return "\n".join(lines) + note


def search_policies(query):
    hits = rag.search(query)
    if not hits:
        return "NOT FOUND: no policy text matches that."
    return "\n".join(f"[{c['id']}] {c['text']}" for c, _ in hits)


# ---------- act tools: they only run when the gate (hitl.py) calls execute() after a human approved ----------
def validate(action, args):
    """Return None if the action is allowed, else a short reason. Runs BEFORE a request is created, and again at execution."""
    if action not in FUNCS:
        return f"unknown tool {action!r}"
    customers = load("customers.json")
    appts = load("appointments.json")
    if action == "book_appointment":
        for k in ("customer_id", "service_id", "slot_id"):
            if not args.get(k):
                return f"missing argument {k}"
        cust = customers.get(str(args["customer_id"]))
        if cust is None:
            return f"no customer {args['customer_id']}"
        if cust["balance"] > MAX_BALANCE:
            return (f"customer {args['customer_id']} has an unpaid balance above ${MAX_BALANCE:.0f}, so a new booking "
                    f"is not allowed [payment.txt#1]")
        if not any(s["id"] == args["service_id"] for s in load("services.json")):
            return f"no service {args['service_id']}"
        slot = next((s for s in load("slots.json") if s["slot_id"] == args["slot_id"]), None)
        if slot is None:
            return f"no slot {args['slot_id']}"
        if slot["capacity_left"] <= 0:
            return f"slot {args['slot_id']} is full"
        upcoming = [a for a in appts.values() if a["customer_id"] == args["customer_id"] and a["status"] == "booked"]
        if len(upcoming) >= MAX_UPCOMING:
            return f"customer {args['customer_id']} already has {MAX_UPCOMING} upcoming appointments [booking.txt#0]"
    elif action == "cancel_appointment":
        for k in ("appointment_id", "customer_id"):
            if not args.get(k):
                return f"missing argument {k}"
        a = appts.get(str(args["appointment_id"]))
        if a is None:
            return f"no appointment {args['appointment_id']}"
        if a["customer_id"] != str(args["customer_id"]):
            return f"appointment {args['appointment_id']} does not belong to customer {args['customer_id']}"
        if a["status"] != "booked":
            return f"appointment {args['appointment_id']} is already {a['status']}"
    return None


def book_appointment(customer_id, service_id, slot_id):
    err = validate("book_appointment", {"customer_id": customer_id, "service_id": service_id, "slot_id": slot_id})
    if err:
        return f"NOT DONE: {err}."
    slots, appts = load("slots.json"), load("appointments.json")
    for s in slots:
        if s["slot_id"] == slot_id:
            s["capacity_left"] -= 1
    new_id = f"A-{9001 + len(appts)}"
    appts[new_id] = {"customer_id": customer_id, "service_id": service_id, "slot_id": slot_id, "status": "booked"}
    save("slots.json", slots)
    save("appointments.json", appts)
    return f"BOOKED appointment {new_id}: {service_id} in slot {slot_id} for {customer_id}."


def cancel_appointment(appointment_id, customer_id):
    err = validate("cancel_appointment", {"appointment_id": appointment_id, "customer_id": customer_id})
    if err:
        return f"NOT DONE: {err}."
    appts, slots = load("appointments.json"), load("slots.json")
    a = appts[appointment_id]
    a["status"] = "cancelled"
    for s in slots:
        if s["slot_id"] == a["slot_id"]:
            s["capacity_left"] += 1
    save("appointments.json", appts)
    save("slots.json", slots)
    return f"CANCELLED appointment {appointment_id} for {customer_id}."


FUNCS = {"search_services": search_services, "check_availability": check_availability,
         "search_policies": search_policies, "book_appointment": book_appointment,
         "cancel_appointment": cancel_appointment}


def execute(action, args):
    """Actually perform an action. Only the gate may call this. Every failure becomes an ERROR string, never an exception."""
    if action in DOWN:
        return f"ERROR: the {action} tool is unavailable right now."
    func = FUNCS.get(action)
    if func is None:
        return f"ERROR: unknown tool {action!r}."
    try:
        if action == "check_availability":
            return func(args.get("date", ""), args.get("service_id", ""))
        return func(**args)
    except TypeError as e:
        return f"ERROR: bad arguments for {action!r}: {e}"
    except Exception as e:                      # a broken tool must not break the loop
        return f"ERROR: tool {action} failed: {e!r}"


# ---------- what the model sees (OpenAI function-calling format) ----------
def _tool(name, description, props, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": required}}}


_S = {"type": "string"}
TOOLS = [
    _tool("search_services", "Look up shop services: name, price in dollars, duration and what is included. "
          "Use for any question about what a service costs or includes.", {"query": _S}, ["query"]),
    _tool("check_availability", "List open appointment slots (2-hour drop-off windows) on ONE date, written "
          "YYYY-MM-DD. Optionally pass the service_id (for example S-01).",
          {"date": _S, "service_id": _S}, ["date"]),
    _tool("search_policies", "Search the shop's written policies: hours, booking, cancellation, payment, "
          "warranty, loaner cars.", {"query": _S}, ["query"]),
    _tool("book_appointment", "Request an appointment for a customer. It is only SAVED for a service advisor "
          "to approve. Use only when the customer clearly asks to book, and give the customer id, the service id "
          "and the slot id.", {"customer_id": _S, "service_id": _S, "slot_id": _S},
          ["customer_id", "service_id", "slot_id"]),
    _tool("cancel_appointment", "Request the cancellation of ONE appointment of the customer. It is only SAVED "
          "for a service advisor to approve.", {"appointment_id": _S, "customer_id": _S},
          ["appointment_id", "customer_id"]),
]

if __name__ == "__main__":
    print("tools:", ", ".join(t["function"]["name"] for t in TOOLS))
    print(search_services("oil change"))
    print(check_availability("2026-12-04"))
