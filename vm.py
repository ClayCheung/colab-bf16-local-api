"""Allocate and release only an L4 created in this task's private CLI store."""
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

def main(action):
    os.umask(0o077)
    directory = Path(os.environ["D"]).resolve()
    name = os.environ["S"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise SystemExit("Use a simple session alias.")
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    store = directory / "sessions.json"
    receipt = directory / "owned.json"
    command = ["colab", "--config", str(store)]
    def run(*args):
        return subprocess.check_output([*command, *args], text=True)
    def record(path, text):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(path)
    def endpoints():
        raw = run("sessions")
        print(raw, end="")
        if raw.strip() == "[colab] No active sessions found on server.":
            return set()
        result = set()
        for line in raw.strip().splitlines():
            match = re.match(r"^\[[^\]]+\]\s+(\S+)\s+\|", line)
            if not match:
                raise SystemExit("Unknown session list format. Ask the owner to verify the assignments.")
            result.add(match[1])
        if not result:
            raise SystemExit("Empty response from colab sessions. Cannot verify ownership or release.")
        return result
    def local_endpoint():
        sessions = json.loads(store.read_text()) if store.exists() else {}
        return sessions.get(name, {}).get("endpoint")
    lock = (directory / "vm.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if action == "new":
        if store.exists() or receipt.exists() or (directory / "allocation-attempt").exists():
            raise SystemExit("Use a fresh private task directory for a new allocation. Inspect any previous attempt first.")
        usage = run("usage")
        print(usage, end="")
        record(directory / "usage-before.txt", usage)
        match = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s+compute units", usage, re.I)
        if not match or Decimal(match[1]) <= 0:
            raise SystemExit("Stop and ask the owner. The SSH workflow requires a readable positive balance.")
        previous = endpoints()
        record(directory / "allocation-attempt", "L4\n")
        result = subprocess.run([*command, "new", "-s", name, "--gpu", "L4"])
        endpoint = local_endpoint()
        if not endpoint or endpoint in previous:
            raise SystemExit("Could not identify a new owned endpoint. Inspect colab sessions with the owner before retrying.")
        record(receipt, json.dumps({"name": name, "endpoint": endpoint}))
        accelerator = json.loads(store.read_text())[name].get("accelerator")
        if str(accelerator).upper() != "L4":
            raise SystemExit("Unexpected GPU after allocation. Run python3 vm.py release now.")
        if result.returncode:
            raise SystemExit("Allocation recorded a new endpoint but failed. Run python3 vm.py release now.")
        print("Owned L4 recorded. Run python3 vm.py release when the task ends, including on failure.")
    elif action == "release":
        if not receipt.exists():
            raise SystemExit("No ownership receipt for this task. A borrowed runtime belongs to its owner.")
        owner = json.loads(receipt.read_text())
        endpoint = owner["endpoint"]
        if owner["name"] != name:
            raise SystemExit("Session alias differs from the ownership receipt.")
        if endpoint in endpoints():
            if local_endpoint() != endpoint:
                raise SystemExit("Private store differs from receipt. Stop and check with the owner.")
            print(run("stop", "-s", name))
        if endpoint in endpoints():
            raise SystemExit("The owned endpoint is still listed. Verify release before continuing.")
        print("Owned assignment is absent. Waiting ten minutes for billing to settle.", flush=True)
        time.sleep(600)
        usage = run("usage")
        record(directory / "usage-after-10min.txt", usage)
        print(usage)
    else:
        raise SystemExit("Usage: python3 vm.py new|release")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) == 2 else "")
