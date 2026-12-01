#!/usr/bin/env bash
set -euo pipefail
# Loopback traffic must stay local even when the host normally uses an HTTP proxy.
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}${no_proxy:+,$no_proxy}"
export no_proxy="$NO_PROXY"
: "${D:?Set D to the private task directory containing api-key}"
export ANTHROPIC_BASE_URL="http://127.0.0.1:${ANTHROPIC_PORT:-18101}"
export ANTHROPIC_AUTH_TOKEN
ANTHROPIC_AUTH_TOKEN="$(cat "$D/api-key")"
export ANTHROPIC_MODEL=xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$ANTHROPIC_MODEL" ANTHROPIC_DEFAULT_SONNET_MODEL="$ANTHROPIC_MODEL"
export ANTHROPIC_DEFAULT_OPUS_MODEL="$ANTHROPIC_MODEL" CLAUDE_CODE_SUBAGENT_MODEL="$ANTHROPIC_MODEL"
: "${ANTHROPIC_AUTH_TOKEN:?Empty local API key}"
# Explicit third-party-provider settings otherwise take precedence over the local URL.
export CLAUDE_CODE_USE_BEDROCK=0 CLAUDE_CODE_USE_VERTEX=0 CLAUDE_CODE_USE_FOUNDRY=0
unset ANTHROPIC_API_KEY
exec claude --model "$ANTHROPIC_MODEL" "$@"
