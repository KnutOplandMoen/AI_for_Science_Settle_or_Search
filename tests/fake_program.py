"""A stand-in for the command-line programs of the subscription backends. No network.

Started as `python fake_program.py <claude|codex> <arguments of the real program...>`, it
reads the prompt from standard input and prints the stream of events the real program prints.
Its behaviour is set by the environment variable `FAKE_PROGRAM` (JSON), all keys optional:

    model       the model the reply names (claude only; default: the one asked for)
    thinking    reasoning tokens of the reply (default 0)
    five_hour   share of the five-hour window reported after the call (claude only)
    seven_day   share of the weekly window (claude only)
    overage     the account draws on extra usage (claude only)
    error       print this error message in place of a reply
    fail_file   a file with a number: that many calls fail with a transient error first
    stderr      what such a failing call writes to standard error
    tool        the reply calls a tool
    text        the reply text (default: a valid tile derived from a hash of the prompt)
    record      a file to which the call (arguments, selected environment, prompt) is appended
"""
import hashlib
import json
import os
import re
import sys


def main() -> None:
    kind, arguments = sys.argv[1], sys.argv[2:]
    prompt = sys.stdin.read()
    settings = json.loads(os.environ.get("FAKE_PROGRAM") or "{}")
    if settings.get("record"):
        visible = {name: value for name, value in os.environ.items()
                   if name.startswith(("CLAUDE", "ANTHROPIC", "CODEX", "OPENAI", "VSCODE"))}
        with open(settings["record"], "a", encoding="utf-8") as record:
            record.write(json.dumps({"kind": kind, "arguments": arguments, "environment": visible,
                                     "prompt": prompt, "cwd_entries": os.listdir(".")}) + "\n")
    flag = "--model" if kind == "claude" else "-m"
    model = settings.get("model") or arguments[arguments.index(flag) + 1]
    failing = settings.get("fail_file")
    if failing and os.path.exists(failing):
        left = int(open(failing, encoding="utf-8").read() or 0)
        if left > 0:
            open(failing, "w", encoding="utf-8").write(str(left - 1))
            print(json.dumps({"type": "system", "subtype": "init", "session_id": "secret-session", "cwd": os.getcwd()}))
            print(settings.get("stderr") or "Error: connection reset", file=sys.stderr)
            sys.exit(1)
    text = settings.get("text")
    if text is None:
        shape = [int(n) for n in re.search(r"arranged as ([\d x]+)\.", prompt).group(1).split(" x ")]
        h = int(hashlib.sha256(prompt.encode()).hexdigest()[:12], 16)
        text = "ANSWER: (" + ", ".join(str(1 + (h >> (8 * i)) % n) for i, n in enumerate(shape)) + ")"
    thinking = int(settings.get("thinking", 0))
    events = []
    if kind == "claude":
        if settings.get("error"):
            events.append({"type": "result", "subtype": "success", "is_error": True, "result": settings["error"],
                           "api_error_status": settings.get("status")})
        else:
            content = ([{"type": "thinking", "thinking": ""}] if thinking else []) + [{"type": "text", "text": text}]
            if settings.get("tool"):
                content.append({"type": "tool_use", "name": "Bash", "input": {}})
            events.append({"type": "system", "subtype": "init", "session_id": "secret-session", "cwd": os.getcwd()})
            events.append({"type": "assistant", "session_id": "secret-session",
                           "message": {"model": model, "content": content}})
            events.append({"type": "rate_limit_event", "rate_limit_info": {
                "status": "allowed", "isUsingOverage": bool(settings.get("overage")),
                "unifiedWindows": {"five_hour": {"utilization": settings.get("five_hour", 0.1)},
                                   "seven_day": {"utilization": settings.get("seven_day", 0.2)}}}})
            events.append({"type": "result", "subtype": "success", "is_error": False, "result": text,
                           "stop_reason": "end_turn", "session_id": "secret-session", "total_cost_usd": 0.002,
                           "num_turns": 1, "modelUsage": {model: {}},
                           "usage": {"input_tokens": 2, "cache_creation_input_tokens": 100,
                                     "cache_read_input_tokens": 600, "output_tokens": 8 + thinking,
                                     "output_tokens_details": {"thinking_tokens": thinking}}})
    else:
        events.append({"type": "thread.started", "thread_id": "secret-thread"})
        events.append({"type": "turn.started"})
        if settings.get("error"):
            events.append({"type": "error", "message": settings.get("notice") or settings["error"]})
            events.append({"type": "turn.failed", "error": {"message": settings["error"]}})
        else:
            events.append({"type": "item.completed", "item": {"type": "error", "message": "Code Mode is unavailable"}})
            if settings.get("tool"):
                events.append({"type": "item.completed", "item": {"type": "command_execution", "command": "ls"}})
            if thinking:
                events.append({"type": "item.completed", "item": {"type": "reasoning", "text": ""}})
            events.append({"type": "item.completed", "item": {"type": "agent_message", "text": text}})
            events.append({"type": "turn.completed", "usage": {
                "input_tokens": 3800, "cached_input_tokens": 3400, "output_tokens": settings.get("output", 12 + thinking),
                "reasoning_output_tokens": thinking}})
    for event in events:
        print(json.dumps(event))


if __name__ == "__main__":
    main()
