"""Exercise real client processes with a fresh read-only file challenge for each."""
import asyncio
import json
import os
import secrets
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TIMEOUT = 180


def run_cli(args, cwd):
    env = {**os.environ, "D": str(Path(os.environ["D"]).resolve()),
           "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
    with subprocess.Popen(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise RuntimeError(f"{args[0].name} did not finish within {TIMEOUT}s") from None
    if process.returncode:
        raise RuntimeError(f"{args[0].name} exited {process.returncode}: {stderr[-650:]}")
    return [json.loads(line) for line in stdout.splitlines() if line.strip()]


def verify_codex(probe, secret):
    events = run_cli([ROOT / "codex-local.sh", "--skip-git-repo-check", "--json",
                      "Use exec_command to run cat probe.txt in the current directory. "
                      "Reply with the exact text from that file."], probe.parent)
    items = [e["item"] for e in events if e["type"] == "item.completed"]
    read = any(i["type"] == "command_execution" and i.get("exit_code") == 0
               and secret in (i.get("aggregated_output") or "") for i in items)
    replies = [i["text"] for i in items if i["type"] == "agent_message"]
    complete = any(e["type"] == "turn.completed" for e in events)
    if not (read and replies and secret in replies[-1] and complete):
        raise RuntimeError(f"Codex tool loop incomplete (read={read}, turn completed={complete}, "
                           f"matched final answer={bool(replies and secret in replies[-1])})")


def read_prompt(probe):
    return f"Use the Read tool to read {probe}. Reply with the exact text from that file."


def verify_claude(probe, secret):
    events = run_cli([ROOT / "claude-local.sh", "-p", read_prompt(probe),
                      "--tools", "Read", "--allowedTools", "Read", "--strict-mcp-config",
                      "--setting-sources", "", "--no-session-persistence",
                      "--output-format", "stream-json", "--verbose"], probe.parent)
    ids = set()
    got_result = got_answer = False
    for event in events:
        for block in event.get("message", {}).get("content", []):
            if not isinstance(block, dict):
                continue
            if block["type"] == "tool_use" and block["name"] == "Read":
                ids.add(block["id"])
            if (block["type"] == "tool_result" and block["tool_use_id"] in ids
                    and not block.get("is_error") and secret in str(block.get("content"))):
                got_result = True
        if event["type"] == "result" and not event.get("is_error"):
            got_answer = secret in (event.get("result") or "")
    if not (got_result and got_answer):
        raise RuntimeError(f"Claude Code tool loop incomplete (Read={bool(ids)}, "
                           f"matching tool result={got_result}, matching final answer={got_answer})")


async def verify_sdk(probe, secret, model, key, base):
    try:
        from claude_agent_sdk import (ClaudeAgentOptions, ResultMessage, ToolResultBlock,
                                     ToolUseBlock, query)
    except ImportError as error:
        raise RuntimeError("Install claude-agent-sdk in the Python used for --clients sdk") from error
    bypass = ",".join(v for v in ("127.0.0.1", "localhost", os.getenv("NO_PROXY"),
                                  os.getenv("no_proxy")) if v)
    options = ClaudeAgentOptions(
        model=model, cwd=probe.parent, cli_path=shutil.which("claude"),
        tools=["Read"], allowed_tools=["Read"], setting_sources=[], strict_mcp_config=True,
        max_turns=3, extra_args={"no-session-persistence": None},
        env={"NO_PROXY": bypass, "no_proxy": bypass, "ANTHROPIC_BASE_URL": base, "ANTHROPIC_AUTH_TOKEN": key, "ANTHROPIC_API_KEY": "",
             "ANTHROPIC_MODEL": model, "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
             "ANTHROPIC_DEFAULT_SONNET_MODEL": model, "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
             "CLAUDE_CODE_USE_BEDROCK": "0", "CLAUDE_CODE_USE_VERTEX": "0",
             "CLAUDE_CODE_USE_FOUNDRY": "0", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"},
    )
    ids = set()
    got_result = got_answer = False
    async for event in query(prompt=read_prompt(probe), options=options):
        for block in getattr(event, "content", []):
            if isinstance(block, ToolUseBlock) and block.name == "Read":
                ids.add(block.id)
            if (isinstance(block, ToolResultBlock) and block.tool_use_id in ids
                    and not block.is_error and secret in str(block.content)):
                got_result = True
        if isinstance(event, ResultMessage) and not event.is_error:
            got_answer = secret in (event.result or "")
    if not (got_result and got_answer):
        raise RuntimeError(f"Agent SDK tool loop incomplete (Read={bool(ids)}, "
                           f"matching tool result={got_result}, matching final answer={got_answer})")


def verify_clients(clients, model, key, base):
    for name in clients:
        with tempfile.TemporaryDirectory(prefix="colab-client-") as directory:
            probe = Path(directory).resolve() / "probe.txt"
            secret = "COLAB_PROBE_" + secrets.token_hex(6)
            probe.write_text(secret + "\n")
            if name == "sdk":
                asyncio.run(asyncio.wait_for(verify_sdk(probe, secret, model, key, base), TIMEOUT))
            elif name == "codex":
                verify_codex(probe, secret)
            else:
                verify_claude(probe, secret)
        print(f"{name}: tool call, local file result and final answer verified", flush=True)
