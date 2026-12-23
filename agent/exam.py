"""Lets Claude do tasks.py's tasks at simulated desks, through Claude Code and server.py, and counts how many it gets done. It
uses your Claude Code login. Claude says what it did, but only the simulator is asked whether it worked.

    uv run agent/exam.py                                         every task once
    uv run agent/exam.py --tasks one,sort --seeds 3 --model haiku
"""
import argparse
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from tasks import TASKS  # noqa: E402

LONGEST = 900  # s for one task


def sit(task, seed, args):
    """One task at one desk, by a Claude that has only the arm's tools. Returns how it went."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]  # a free one
    log = args.out / f"{args.model}_{task}_{seed}"
    log.mkdir(parents=True)
    config = log / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {"arm": {"type": "http", "url": f"http://127.0.0.1:{port}/mcp"}}}))
    with open(log / "server.txt", "w") as said:
        server = subprocess.Popen([sys.executable, HERE / "server.py", "--fast", "--task", task, "--seed", str(seed), "--view", args.view, "--port", str(port), "--log", log,
                                   *(["--eye", args.eye] if args.eye else []), *(["--policy", args.policy] if args.policy else [])], stdout=said, stderr=said)
        try:
            while socket.socket().connect_ex(("127.0.0.1", port)):
                if server.poll() is not None:
                    raise SystemExit(f"The server didn't start: see {log / 'server.txt'}")
                time.sleep(.3)
            began = time.time()
            run = subprocess.run([shutil.which("claude"), "-p", args.ask or TASKS[task][0], "--mcp-config", config, "--strict-mcp-config", "--tools", "", "--allowedTools", "mcp__arm",
                                  "--setting-sources", "", "--model", args.model, "--effort", args.effort, "--output-format", "json", "--no-session-persistence"],
                                 stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", timeout=LONGEST, cwd=tempfile.gettempdir())
            took = time.time() - began
        except subprocess.TimeoutExpired:
            run, took = None, LONGEST
        finally:
            server.terminate()
            server.wait()
    said = json.loads(run.stdout) if run and run.stdout.startswith("{") else {"result": run.stderr if run else "ran out of time"}
    calls = [json.loads(line) for line in (log / "log.jsonl").read_text().splitlines()] if (log / "log.jsonl").exists() else []
    return dict(model=args.model, effort=args.effort, view=args.view, task=task, seed=seed, done=bool(calls and calls[-1]["done"]), programs=sum(c["tool"] == "run" for c in calls),
                turns=said.get("num_turns"), arm_s=calls[-1]["clock"] if calls else 0, wall_s=took, dollars=said.get("total_cost_usd"), said=said["result"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", default=",".join(t for t in TASKS if t not in ("tidy", "empty")))
    ap.add_argument("--seeds", type=int, default=1, help="desks for each task")
    ap.add_argument("--first", type=int, default=0, help="the first of them")
    ap.add_argument("--model", default="opus")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--view", default="stand")
    ap.add_argument("--eye", help="another calibration than server.py's")
    ap.add_argument("--policy", help="give it a small model to hand jobs to: see server.py")
    ap.add_argument("--ask", help="ask something else")
    ap.add_argument("--at-once", type=int, default=3)
    ap.add_argument("--out", type=Path, default=HERE / "logs" / time.strftime("exam_%Y-%m-%d_%H%M%S"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [(t, s) for s in range(args.first, args.first + args.seeds) for t in args.tasks.split(",")]
    with ThreadPoolExecutor(args.at_once) as pool, open(args.out / "exam.jsonl", "a") as f:
        for r in pool.map(lambda job: sit(*job, args), todo):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{r['task']:8s} {r['seed']:2d}  {'done' if r['done'] else 'NOT done'}  {r['programs']} programs, arm {r['arm_s']:.0f} s, all {r['wall_s']:.0f} s, ${r['dollars'] or 0:.2f}  {r['said'][:90]!r}", flush=True)
    rows = [json.loads(line) for line in (args.out / "exam.jsonl").read_text().splitlines()]
    print(f"{args.model}: {sum(r['done'] for r in rows)} of {len(rows)} done")


if __name__ == "__main__":
    main()
