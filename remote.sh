#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${D:?Set D to your private task directory}" "${S:?Set S to your session alias}"
[[ "$S" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Use a simple alphanumeric session alias.' >&2; exit 1; }
cd "$(dirname "$0")"
cli=(colab --config "$D/sessions.json")
"${cli[@]}" status -s "$S" >/dev/null
# Some CLI versions print notebook tracebacks yet exit zero. Only a completed cell prints the marker.
run_cell() {
  local stage=$1
  shift
  local marker="COLAB_CELL_${stage}_OK"
  local output
  output=$(mktemp "$D/$stage-XXXXXX")
  { cat; printf '\nprint("%s")\n' "$marker"; } |
    "${cli[@]}" exec -s "$S" --timeout 900 --env "MODEL_PRECISION=${MODEL_PRECISION:-bf16}" "$@" |
    tee "$output"
  grep -Fxq "$marker" "$output" || { echo "Remote $stage did not complete." >&2; return 1; }
}
case "${1:-}" in
  load) run_cell load < load_bf16.py ;;
  serve)
    python3 - "$D/api-key" <<'PY'
import os,secrets,sys
from pathlib import Path
p=Path(sys.argv[1])
if not p.exists():
    with os.fdopen(os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'w') as f:
        f.write(secrets.token_urlsafe(36)+'\n')
if not p.read_text().strip(): raise SystemExit('Empty API key.')
PY
    key="/content/colab-bf16-$S.key"
    "${cli[@]}" upload -s "$S" "$D/api-key" "$key"
    run_cell serve --env "COLAB_REMOTE_KEY_FILE=$key" --env "BF16_PORT=${BF16_PORT:-8090}" < serve_bf16.py ;;
  stop)
    key="/content/colab-bf16-$S.key"
    run_cell stop --env "COLAB_REMOTE_KEY_FILE=$key" --env "BF16_PORT=${BF16_PORT:-8090}" <<'PYTHON'
import os
from pathlib import Path
owner = (os.environ["COLAB_REMOTE_KEY_FILE"], os.environ.get("BF16_PORT", "8090"))
if globals().get("bf16_api_owner") != owner:
    raise RuntimeError("No matching service owner in this kernel. Leave other services untouched.")
bf16_api_server.should_exit = True
bf16_api_thread.join(60)
if bf16_api_thread.is_alive():
    raise RuntimeError("Service is still draining. Check ongoing requests.")
Path(owner[0]).unlink(missing_ok=True)
print("Task API stopped. Notebook kernel retained.")
PYTHON
    ;;
  *) echo 'Usage: ./remote.sh {load|serve|stop}' >&2; exit 2 ;;
esac
