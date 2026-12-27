"""Runs before each git commit that Claude makes here. If that changes the arm's own code, a second model reads the change and says whether it helps across tasks and things, or is a
one-off fix. A one-off is blocked, and Claude gets the reason. ONE_OFF="why it is fine" in front of git commit lets it through all the same, and Joseph is told."""
import json
import os
import re
import shutil
import subprocess
import sys

RULE = """You check changes to the software of a small robot arm before they are committed. Its owner wants one general harness that adapts to any task and any object and gets better
by itself, not a pile of fixes for the job that was run last. So for each change say whether it is a one-off.

A one-off only helps one job, one object or one situation: an object's name, size or place typed into logic that all jobs share; a number tuned until one run worked; a branch for one
job's order of steps; a hint to the planning model on how to do one particular job; a patch over one observed failure that leaves its cause in place.

Not a one-off: what works the same for other objects and jobs. Numbers taken from the thing's own measured size, or learnt while running. Facts about this arm, its motors and its cameras.
A fix at the cause in code that all moves use. Making all moves quicker. Tests, notes, web pages, simulated scenes. A skill in agent/moves/ may be about one kind of thing, such as pouring
out a cup, and may mention it, as long as the change doesn't tie it closer to one single object. An object's name in a comment, a docstring or a test is fine.

Judge what the lines that changed do, not what they are called. If it is mixed, name the part that is a one-off. If you are not sure, it is not a one-off."""
SAYS = {"type": "object", "properties": {"one_off": {"type": "boolean"}, "why": {"type": "string", "description": "one or two plain sentences, naming the file and the line"},
        "instead": {"type": "string", "description": "if it is a one-off: in one sentence, how the same would hold for any thing or task"}}, "required": ["one_off", "why", "instead"]}


def changes(repo, command):
    """What the commit may hold. git add often stands in the same command, so nothing is staged yet: everything that differs from the last commit counts."""
    git = lambda *a: subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    code = ("agent", "vla", "labs", "*.py")
    new = [f for f in {*git("ls-files", "--others", "--exclude-standard", "--", *code).splitlines(), *re.findall(r"[\w./-]+\.py", command)}
           if f in command and os.path.isfile(os.path.join(repo, f)) and not git("ls-files", "--", f)]
    return git("diff", "HEAD", "--", *code) + "".join(f"\nnew file {f}:\n{open(os.path.join(repo, f), encoding='utf-8', errors='replace').read()}" for f in new)


def main():
    command = json.load(sys.stdin).get("tool_input", {}).get("command", "")
    if not re.search(r"\bgit\b[^|;&\n]*\scommit\b", command):
        return
    diff = changes(os.environ["CLAUDE_PROJECT_DIR"], command)
    if not diff.strip():
        return
    ask = f"The command that commits it, with its message:\n{command[:3000]}\n\nThe change:\n{diff[:90000]}"
    run = subprocess.run([shutil.which("claude"), "-p", "--model", "sonnet", "--effort", "low", "--system-prompt", RULE, "--tools", "", "--strict-mcp-config", "--setting-sources", "",
                          "--no-session-persistence", "--output-format", "json", "--json-schema", json.dumps(SAYS)], input=ask, capture_output=True, text=True, encoding="utf-8", timeout=100)
    says = json.loads(run.stdout)["structured_output"]
    if not says["one_off"]:
        return
    if fine := re.search(r"""ONE_OFF=(["'])(.+?)\1""", command):
        return print(json.dumps(dict(systemMessage=f"Committed although the check calls it a one-off fix: {says['why']} Claude's reason: {fine[2]}")))
    print(json.dumps(dict(hookSpecificOutput=dict(hookEventName="PreToolUse", permissionDecision="deny", permissionDecisionReason=f"This looks like a one-off fix. {says['why']} Instead: "
          f"{says['instead']} Joseph wants changes that hold across tasks and things. Make it general, or, if the check is wrong, put ONE_OFF=\"why it is fine\" in front of git commit."))))


try:
    main()
except Exception as no:  # a check that can't run must not stop the work, but he should know
    print(json.dumps(dict(systemMessage=f"The check for one-off fixes couldn't run: {no!r}"[:400])))
