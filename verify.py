"""Smoke tests for both private local endpoints. Run after starting local.sh."""
import argparse
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

model = "xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic"
key = (Path(os.environ["D"]) / "api-key").read_text().strip()
client = build_opener(ProxyHandler({}))
oai = "http://127.0.0.1:" + os.environ.get("OPENAI_PORT", "18100") + "/v1"
ant = "http://127.0.0.1:" + os.environ.get("ANTHROPIC_PORT", "18101") + "/v1"

def call(url, body=None, auth=True, protocol="openai", credential=None):
    credential = key if credential is None else credential
    headers = {"Content-Type": "application/json"}
    if protocol == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
        if auth:
            headers["x-api-key"] = credential
    elif auth:
        headers["Authorization"] = "Bearer " + credential
    req = Request(url, headers=headers, data=json.dumps(body).encode() if body is not None else None)
    return client.open(req, timeout=90)

def check_messages(url, body, protocol):
    parts = []
    ended = False
    reason = None
    with call(url, {**body, "stream": True}, protocol=protocol) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if protocol == "openai" and data == b"[DONE]":
                ended = True
                break
            event = json.loads(data)
            if protocol == "anthropic":
                delta = event.get("delta", {})
                parts.append(delta.get("text") or "")
                reason = delta.get("stop_reason") or reason
                if event.get("type") == "message_stop":
                    ended = True
                    break
            else:
                for choice in event.get("choices", []):
                    parts.append(choice.get("delta", {}).get("content") or "")
                    reason = choice.get("finish_reason") or reason
    text = "".join(parts).strip()
    assert ended and reason == ("end_turn" if protocol == "anthropic" else "stop"), (protocol, reason)
    assert "北京" in text and "<|" not in text, (protocol, text[:80])
    print(protocol, "stream:", reason, text)

def check_auth(url, body=None, protocol="openai"):
    for credential in (None, "invalid-colab-smoke-token"):
        try:
            with call(url, body, auth=credential is not None, protocol=protocol, credential=credential):
                raise AssertionError(f"{protocol} accepted missing or invalid credentials")
        except HTTPError as error:
            # A wrong key is looked up as a virtual key by the pinned, database-free LiteLLM.
            if protocol == "anthropic" and credential and error.code == 400:
                error_type = json.load(error).get("error", {}).get("litellm_error_type")
                assert error_type == "no_db_connection", (protocol, error_type)
            else:
                assert error.code in (401, 403), (protocol, error.code)
    print(protocol, "rejects missing and incorrect credentials", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clients", nargs="+", choices=("codex", "claude", "sdk"), default=(),
                        help="Also verify client tool calls, local results and final answers")
    args = parser.parse_args()
    check_auth(oai + "/models")
    with call(oai + "/models") as response:
        assert model in [m["id"] for m in json.load(response)["data"]]
    base = {"model": model, "temperature": 0, "max_tokens": 32,
            "messages": [{"role": "user", "content": "只回答城市名：中国的首都是哪里？"}]}
    if not key:
        raise ValueError("Empty API key")
    check_auth(ant + "/messages", base, protocol="anthropic")
    with call(oai + "/responses/input_tokens", {"model": model, "input": "Count a short request."}) as response:
        count = json.load(response).get("input_tokens")
    assert isinstance(count, int) and count > 0, count
    print("Responses input tokens:", count, flush=True)
    check_messages(oai + "/chat/completions", base, "openai")
    check_messages(ant + "/messages", base, "anthropic")
    with call(oai + "/responses", {"model": model, "input": "Reply only with the digit for 3 + 4.",
                                   "temperature": 0, "max_output_tokens": 16,
                                   "client_metadata": {"client": "smoke-test"}}) as response:
        items = json.load(response)["output"]
    text = "".join(c["text"] for m in items for c in m.get("content", []) if c["type"] == "output_text")
    assert text.strip() == "7", text
    print("Responses:", text.strip(), flush=True)
    if args.clients:
        from verify_clients import verify_clients
        verify_clients(args.clients, model, key, ant.removesuffix("/v1"))

if __name__ == "__main__":
    main()
