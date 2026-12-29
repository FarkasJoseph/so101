"""Writes what happened in each job of the arm as text, one file for each: what Opus saw, thought and planned, what the arm did, what came of it, what the quick eyes said, and what it imagined.

    uv run agent/runs.py                          all of logs/brain.jsonl into agent/runs
    uv run agent/runs.py --since "2026-12-28 19:00" --to somewhere

No pictures: those stay on this computer.
"""
import argparse
import ast
import json
import re
import time
from pathlib import Path

HERE = Path(__file__).parent


def as_python(line):
    """A program that the log has in one line, with " / " where a new one began. That can also have been a division, so it takes what makes sense as Python."""
    parts = line.split(" / ")
    out = parts[0]
    for part in parts[1:]:
        starts = part.startswith(" ") or re.match(r"(for|if|elif|else|def|while|try|except|finally|return|print|raise|import|from|with)\b|[a-z_][\w.\[\]'\", ]* = |[a-z_]\w*\(", part)
        out += "\n" + part if starts and out.count("(") == out.count(")") and out.count("[") == out.count("]") else " / " + part
    for program in (out, line.replace(" / ", "\n"), line):
        try:
            ast.parse(program)
            return program
        except SyntaxError:
            continue
    return out


def code(program):
    program = as_python(program.strip())
    return f"`{program}`" if "\n" not in program and len(program) < 110 else f"\n```python\n{program}\n```\n"


def steps(plan):
    """A plan, "a, then b", as code."""
    return ", then ".join(code(step) for step in plan.split(", then ")) if plan else ""


def told(e, was):
    """One entry of the log in words, or "" if it says nothing new. was: the last plan that was written down."""
    what = e["what"]
    if what == "think":
        plan = e["next"]
        lines = [f"**Opus** ({e['took']}): {e['see']}"] + [f"*It thought:* {e.get('thought', '').strip()}"] * bool(e.get("thought"))
        if e["ok"]:
            lines.append("**Stops the arm.**")
        lines.append((f"Plans: {steps(plan)}" if plan != was.get("plan") else "The plan stays.") if plan else "Plans nothing yet.")
        lines[-1] += f" Because: {e['why']}" * bool(e["why"]) + " **Done.**" * bool(e["done"])
        was["plan"] = plan
        return "  \n".join(lines)
    if what == "move":
        return f"**The arm** begins {code(e['move'])}"
    if what == "came":
        return "**The arm** is through. " + e["came"].replace(" / ", "  \n")
    if what == "look":
        return f"**Quick eyes** ({e['took']}): is this so? {e['claim']} **{e['says']}**"
    if what == "idea":
        return f"**Opus imagines** {e['which']}: {code(e['program'])}"
    if what == "dream":
        return f"**In a copy of the desk** ({e['took']}), {e['which']}:  \n" + e["came"][:900].replace(" / ", "  \n")
    if what == "sure":
        return "**In more copies, each a little otherwise:** " + e["came"].replace(" / ", "  \n")
    if what == "help":
        return f"**A helper** ({e['took']}) works out: {e['job']}  \nSees: {e['see']}" + f"  \n*It thought:* {e.get('thought', '').strip()}" * bool(e.get("thought")) + (f"  \nHas a way: {code(e['good'])}" if e["good"] else f"  \nTries {e['tries']} ways.") + f" {e['why']}"
    if what == "say":
        return f"**Opus says:** {e['words']}"
    if what == "heard":
        return f"**The person says:** {e['words']}"
    if what == "learnt":
        return f"**Opus notes down:** {e['line']}"
    if what == "notes":
        return f"**Opus puts its notebook right**, {e['strike']}, and writes:{e['write']}"
    if what in ("mend", "grow"):
        return f"**After the job, in the background:** {e['line']}"
    if what in ("stop", "halt", "lost"):
        return f"**{'Opus breaks the move off' if what == 'stop' else 'Somebody stops the arm' if what == 'halt' else 'Something went wrong'}:** {e['why']}"
    if what == "list":
        return f"**Opus puts the list right:** {code(e['move'])}"
    return ""


def jobs(entries):
    """The log cut where the person has said something new, and that began a job."""
    out = []
    for e in entries:
        if e["what"] == "heard" and (not out or any(x["what"] in ("came", "think") for x in out[-1])):
            out.append([])
        if out:
            out[-1].append(e)
    return out


def written(job):
    """(the file's name, its text, a line for the table)."""
    began, order = job[0]["at"], job[0]["words"].strip()
    end = next((e["at"] for e in job if e["what"] == "think" and e["done"]), None)
    last = end or max([e["at"] for e in job if e["what"] in ("came", "think", "say")], default=began)
    thoughts, moves = [e for e in job if e["what"] == "think" and e["at"] <= last + 1], [e for e in job if e["what"] == "move" and e["at"] <= last + 1]
    busy, since = 0, None
    for e in job:
        if e["what"] == "move":
            since = e["at"]
        elif e["what"] == "came" and since:
            busy, since = busy + e["at"] - since, None
    waited = max(0, last - began - busy)
    how = "Opus called it done" if end else "it ended without that"
    when, name = time.strftime("%d %b %H:%M", time.localtime(began)), time.strftime("%Y-%m-%d_%H%M%S", time.localtime(began))
    head = f"# {when}: {order[:90]}{'…' * (len(order) > 90)}\n\n> {order}\n\n{last - began:.0f} s, {how}. {len(moves)} moves, {len(thoughts)} thoughts, and for {waited:.0f} s no move was running.\n"
    was, lines = {}, []
    for e in job[1:]:
        if words := told(e, was):
            s = int(e["at"] - began)
            lines.append(f"`{s // 60}:{s % 60:02}` {words}")
    return name + ".md", head + "\n" + "\n\n".join(lines) + "\n", f"| [{when}]({name}.md) | {order[:120].replace('|', '/')} | {last - began:.0f} s | {len(moves)} | {len(thoughts)} | {waited:.0f} s | {'yes' if end else 'no'} |"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", type=Path, default=HERE / "logs" / "brain.jsonl")
    ap.add_argument("--to", type=Path, default=HERE / "runs")
    ap.add_argument("--since", default="2026-01-01 00:00", help="only jobs from then on, like 2026-12-28 19:00")
    args = ap.parse_args()
    since, entries = time.mktime(time.strptime(args.since, "%Y-%m-%d %H:%M")), []
    for line in args.log.read_text("utf-8").splitlines():
        try:
            entries.append(json.loads(line))
        except ValueError:  # cut off as the computer went down
            continue
    args.to.mkdir(exist_ok=True)
    rows = []
    for job in jobs(e for e in entries if e.get("at", 0) >= since):
        if any(e["what"] == "came" for e in job):
            name, text, row = written(job)
            (args.to / name).write_text(text, "utf-8")
            rows.append(row)
    print("\n".join(["| When | What was asked | Time | Moves | Thoughts | No move running | Opus called it done |", "|---|---|---|---|---|---|---|", *rows]))


if __name__ == "__main__":
    main()
