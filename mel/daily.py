"""Daily refresh: rebuild every study, log what moved in JOURNAL.md, commit, and push with --push.

    python -m mel.daily            # rebuild + journal, no git
    python -m mel.daily --push     # also commit and push (the scheduled run)
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys

from .report import RESULTS, ROOT, build

JOURNAL = ROOT / "JOURNAL.md"
KEYS = [("holiday", ("us", "windows", "after", "caar"), "US retailers 4 weeks after Black Friday"),
        ("resolution", ("jan", "mean"), "fitness basket in January"),
        ("earnings", ("misses", "windows", "reaction", "caar"), "two-day move on an earnings miss")]


def _get(d, path):
    for k in path:
        d = (d or {}).get(k)
    return d


def _snapshot() -> dict:
    out = {}
    for name, path, _ in KEYS:
        try:
            out[name] = _get(json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8")), path)
        except (OSError, json.JSONDecodeError):
            out[name] = None
    return out


def _git(*args) -> tuple[int, str]:
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def main(push: bool = False) -> int:
    before = _snapshot()
    results = build()
    after = _snapshot()
    through = results[0]["data_through"]
    moved = []
    for name, _, label in KEYS:
        a, b = before.get(name), after.get(name)
        if b is not None:
            moved.append(f"{label} {b * 100:+.2f}%" + (f" (was {a * 100:+.2f}%)" if a is not None and abs(a - b) > 1e-6 else ""))
    today = dt.date.today().isoformat()
    entry = f"- {today}: data refreshed through {through}. " + "; ".join(moved) + "."
    text = JOURNAL.read_text(encoding="utf-8") if JOURNAL.exists() else "# Journal\n\n"
    if f"- {today}: data refreshed" not in text:
        JOURNAL.write_text(text.rstrip("\n") + "\n" + entry + "\n", encoding="utf-8")
    if not push:
        print(entry)
        return 0
    _git("add", "-A")
    code, out = _git("commit", "-m", f"Daily refresh: prices through {through}\n\n"
                     "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    if code and "nothing to commit" in out:
        print("nothing to commit")
        return 0
    code, out = _git("push", "origin", "HEAD")
    print(entry, "| push:", "ok" if code == 0 else out[-300:])
    return code


if __name__ == "__main__":
    sys.exit(main(push="--push" in sys.argv))
