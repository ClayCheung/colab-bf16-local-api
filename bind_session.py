"""Copy just one owner-approved CLI session into a new private task store."""
import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("original_name")
parser.add_argument("destination", type=Path)
parser.add_argument("task_name")
args = parser.parse_args()
record = json.loads(args.source.read_text())[args.original_name].copy()
if not all(record.get(k) for k in ("endpoint", "url", "kernel_id", "token")):
    raise SystemExit("Missing runtime identity. Have the owner identify the existing kernel.")
record["name"] = args.task_name
with os.fdopen(os.open(args.destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
    json.dump({args.task_name: record}, f)
