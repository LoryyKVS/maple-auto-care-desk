# reset_demo.py -- put the invented store back to its starting state and clear every run output.
import os, shutil
from config import DATA_DIR, SEED_DIR, PENDING_DIR, AUDIT_LOG, TRACE_PATH

SEEDED = ("services.json", "slots.json", "customers.json", "appointments.json")


def reset(verbose=True):
    for name in SEEDED:
        shutil.copy(os.path.join(SEED_DIR, name), os.path.join(DATA_DIR, name))
    shutil.rmtree(PENDING_DIR, ignore_errors=True)
    os.makedirs(PENDING_DIR)
    for f in (AUDIT_LOG, TRACE_PATH):
        if os.path.exists(f):
            os.remove(f)
    if verbose:
        print("reset: data/ restored from data/seed/; pending/, audit.jsonl and trace.jsonl cleared")


if __name__ == "__main__":
    reset()
