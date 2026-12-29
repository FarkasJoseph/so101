"""Runs before each git push that Claude makes here. The README has a section on how the harness is right now. If the harness has changed since that was last brought up to date, the push
is blocked, and Claude gets the list of what is new. README_OK="why it still holds" in front of git push lets it through all the same, and Joseph is told."""
import json
import os
import re
import subprocess
import sys

STAMP = r"^\*Updated "  # the line under that section's heading, which changes with it
HARNESS = "agent/*.py", "vla/*.py"  # and in the folders below
PUSH = re.compile(r"\bgit(\s+-[cC]\s+\S+|\s+--?[\w-]+(=\S+)?)*\s+push\b")
QUOTED = re.compile(r"""<<-?\s*(["']?)(\w+)\1.*?^\2$|"[^"]*"|'[^']*'""", re.S | re.M)  # what stands in there isn't run, like a commit's message


def git(*args):
    return subprocess.run(["git", "-C", os.environ["CLAUDE_PROJECT_DIR"], *args], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()


def main():
    command = json.load(sys.stdin).get("tool_input", {}).get("command", "")
    if not PUSH.search(QUOTED.sub("''", command)):
        return
    last = git("log", "-1", "--format=%h", "-G" + STAMP, "--", "README.md")
    new = git("log", "--format=%h %s", f"{last}..HEAD" if last else "HEAD", "--", *HARNESS).splitlines()
    if not new:
        return
    if fine := re.search(r"""README_OK=(["'])(.+?)\1""", command):
        return print(json.dumps(dict(systemMessage=f"Pushed without a newer README. Claude's reason: {fine[2]}")))
    why = "\n".join([f"The README's section on how the harness is right now is as of commit {last or '(none)'}. The harness has had {len(new)} commits since, the newest first:", *new[:40],
                     "Bring that section up to date first, by the rules in its comment: what is new, how the newest try on the real arm went, what still goes wrong, the table, and the line with "
                     "the date. Commit that, then push. If all of it still holds, put README_OK=\"why\" in front of git push."])
    print(json.dumps(dict(hookSpecificOutput=dict(hookEventName="PreToolUse", permissionDecision="deny", permissionDecisionReason=why))))


try:
    main()
except Exception as no:  # a check that can't run must not stop the work, but he should know
    print(json.dumps(dict(systemMessage=f"The check of the README couldn't run: {no!r}"[:400])))
