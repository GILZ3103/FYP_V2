"""PreToolUse hook for research agents: Bash may run only the registry commands named as arguments.

Exit code 2 blocks the call and tells the agent why.
"""

import json
import re
import sys

REGISTRY_CALL = re.compile(
    r"python \"?(?:\./)?\.claude/skills/evidence-registry/scripts/evidence\.py\"? (?P<command>[a-z-]+)"
    r"(?P<words>(?: [^\n;|&<>`$(){}\\!*?]*)?)(?P<input> <<'JSON'\n(?P<body>.*)\nJSON)?\s*", re.DOTALL)


def is_allowed(shell_command, allowed_commands):
    """True for exactly one registry call, with its JSON only through a quoted here-document."""
    call = REGISTRY_CALL.fullmatch(shell_command.strip().replace("\r\n", "\n"))
    if not call or call["command"] not in allowed_commands:
        return False
    return "JSON" not in (call["body"] or "").split("\n")   # an early end marker would start a second command


if __name__ == "__main__":
    sys.stdin.reconfigure(encoding="utf-8")
    if not is_allowed(json.load(sys.stdin)["tool_input"].get("command", ""), sys.argv[1:]):
        print("Blocked: this agent may only run one registry call at a time, from the project folder:\n"
              "python .claude/skills/evidence-registry/scripts/evidence.py <command>\n"
              f"Allowed commands: {', '.join(sys.argv[1:])}. Pass JSON as <<'JSON' ... JSON.", file=sys.stderr)
        sys.exit(2)
