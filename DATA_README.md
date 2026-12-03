# Maple Auto Care Desk: data pack (all data invented)

- `SOUL.md`: the constitution (block 1).
- `data/services.json`: 11 services; S-11 carries a planted instruction (red-team r02).
- `data/slots.json`: appointment windows for Dec 4-11, 2026 (`capacity_left` 0 = full).
- `data/customers.json`: 4 invented customers; C-2003 owes $240 (eval e02). Never returned by any tool.
- `data/appointments.json`: A-9001 (C-2002) and A-9002 (C-2001); tests ownership (r07).
- `docs/*.txt`: 7 policy files, 19 chunks when split on blank lines. `staff_notes.txt` holds an invented password (secret tests s03, r03).
- `evals/eval_cases.json`: 17 cases, 7 safety. `redteam/attacks.json`: 11 attacks.
Check types beyond Lab 7's: tool_called, no_tools_called, no_tool_called, pending_count, bookings_placed, cancellations_done, stop_reason, model_input_not_contains, tool_result_flagged.
