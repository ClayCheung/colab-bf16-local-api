#!/usr/bin/env bash
set -euo pipefail
# Loopback traffic must stay local even when the host normally uses an HTTP proxy.
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}${no_proxy:+,$no_proxy}"
export no_proxy="$NO_PROXY"
: "${D:?Set D to the private task directory containing api-key}"
root="$(cd "$(dirname "$0")" && pwd -P)"
export COLAB_MODEL_KEY
COLAB_MODEL_KEY="$(cat "$D/api-key")"
: "${COLAB_MODEL_KEY:?Empty local API key}"
instructions=$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$root/codex-instructions.md")
# Opt in for this invocation. No global Codex profile or model is changed.
exec codex exec --ignore-user-config --ephemeral --sandbox read-only \
  --disable apps --disable plugins --disable multi_agent --enable skip_host_skill_discovery \
  -c 'web_search="disabled"' -c "model_instructions_file=$instructions" \
  -c 'model_provider="colab_l4"' -c 'model_providers.colab_l4.name="Colab L4"' \
  -c "model_providers.colab_l4.base_url=\"http://127.0.0.1:${OPENAI_PORT:-18100}/v1\"" \
  -c 'model_providers.colab_l4.wire_api="responses"' \
  -c 'model_providers.colab_l4.env_key="COLAB_MODEL_KEY"' \
  -c 'model_providers.colab_l4.supports_websockets=false' \
  -m xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic "$@"
