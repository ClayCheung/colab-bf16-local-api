#!/usr/bin/env bash
# Run the tunnel and Messages adapter for one explicitly selected runtime.
set -euo pipefail
# Loopback traffic must stay local even when the host normally uses an HTTP proxy.
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}${no_proxy:+,$no_proxy}"
export no_proxy="$NO_PROXY"
umask 077
: "${D:?Set D to the absolute private task directory}"
: "${S:?Set S to the approved session alias}"
cd "$(dirname "$0")"
D="$(cd "$D" && pwd -P)"
OPENAI_PORT=${OPENAI_PORT:-18100}
ANTHROPIC_PORT=${ANTHROPIC_PORT:-18101}
BF16_PORT=${BF16_PORT:-8090}
export COLAB_BF16_BASE="http://127.0.0.1:$OPENAI_PORT/v1"
export COLAB_MODEL_KEY
COLAB_MODEL_KEY="$(cat "$D/api-key")"
: "${COLAB_MODEL_KEY:?Missing API key}"
litellm="${LITELLM_BIN:-$D/gateway/bin/litellm}"
[[ -x "$litellm" ]] || { echo 'Install the local LiteLLM environment first.' >&2; exit 1; }
python3 - "$D/sessions.json" "$S" "$OPENAI_PORT" "$ANTHROPIC_PORT" <<'PY'
import json,socket,sys
from pathlib import Path
sessions=json.loads(Path(sys.argv[1]).read_text())
if list(sessions) != [sys.argv[2]] or sessions[sys.argv[2]]['name'] != sys.argv[2]:
    sys.exit('Expected exactly the approved runtime in the private CLI state.')
ports=list(map(int,sys.argv[3:]))
if len(set(ports)) != len(ports): sys.exit('Choose distinct local ports.')
for port in ports:
    with socket.socket() as s: s.bind(('127.0.0.1',port))
PY
colab --config "$D/sessions.json" status -s "$S" >/dev/null
if [[ ! -f "$D/id_ed25519" ]]; then ssh-keygen -q -t ed25519 -N '' -f "$D/id_ed25519"; fi
# An unnamed proxy in a verified single-session store fails closed on 0.8.0.
proxy=$(python3 - "$D" "$(command -v colab)" <<'PY'
import shlex,sys
from pathlib import Path
d=Path(sys.argv[1])
print(shlex.join([sys.argv[2],'--config',str(d/'sessions.json'),'ssh','--proxy-mode','-i',str(d/'id_ed25519')]))
PY
)
ssh -NT -F /dev/null -i "$D/id_ed25519" -o "ProxyCommand=$proxy" \
  -o BatchMode=yes -o IdentitiesOnly=yes -o ExitOnForwardFailure=yes \
  -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$D/known_hosts" \
  -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -o ConnectTimeout=60 \
  -L "127.0.0.1:$OPENAI_PORT:127.0.0.1:$BF16_PORT" root@colab-bf16 &
tunnel_pid=$!
gateway_pid=''
cleanup() {
    if [[ -n "$gateway_pid" ]]; then kill "$gateway_pid" 2>/dev/null || true; fi
    kill "$tunnel_pid" 2>/dev/null || true
    wait "$tunnel_pid" 2>/dev/null || true
    if [[ -n "$gateway_pid" ]]; then wait "$gateway_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
ready=0
for ((i=0; i<60; i++)); do
    kill -0 "$tunnel_pid" 2>/dev/null || { echo 'SSH tunnel ended.' >&2; exit 1; }
    if printf 'Authorization: Bearer %s\n' "$COLAB_MODEL_KEY" | curl --noproxy '*' --max-time 3 -fs -H @- "$COLAB_BF16_BASE/models" >/dev/null; then ready=1; break; fi
    sleep 1
done
((ready)) || { echo 'Remote API did not become ready.' >&2; exit 1; }
export LITELLM_LOCAL_MODEL_COST_MAP=True
"$litellm" --config "$PWD/gateway.yaml" --host 127.0.0.1 --port "$ANTHROPIC_PORT" &
gateway_pid=$!
ready=0
for ((i=0; i<60; i++)); do
    if ! kill -0 "$tunnel_pid" 2>/dev/null || ! kill -0 "$gateway_pid" 2>/dev/null; then
        echo 'Tunnel or gateway exited during startup.' >&2
        exit 1
    fi
    if printf 'Authorization: Bearer %s\n' "$COLAB_MODEL_KEY" | curl --noproxy '*' --max-time 3 -fs -H @- "http://127.0.0.1:$ANTHROPIC_PORT/v1/models" >/dev/null; then
        ready=1
        break
    fi
    sleep 1
done
((ready)) || { echo 'Messages gateway did not become ready.' >&2; exit 1; }
echo "Both local listeners are ready. Run verify.py in a second terminal."
while kill -0 "$tunnel_pid" 2>/dev/null && kill -0 "$gateway_pid" 2>/dev/null; do sleep 2; done
echo 'Tunnel or gateway exited. Check the log before reconnecting.' >&2
exit 1
