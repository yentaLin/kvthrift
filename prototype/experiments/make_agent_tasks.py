"""Write the pilot task set for record_agent_trace (deterministic, no model needed).

Each task needs two lookups: a roster maps a team to a division, a second document maps the
division to a colour.  The answer is one word, so exact-match scoring is meaningful.  Half of
the tasks prepend the project README as context so their prefix reaches about 3k tokens on
Llama-3.1; tool delays differ per document so the tool waits are not all equal.

    python -m experiments.make_agent_tasks --out /path/agent_tasks.json
"""

import argparse
import json
import os
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#        id        team      division  colour    long?  roster delay  divisions delay (s)
SPECS = [("short-1", "Heron", "North", "amber", False, 3, 8),
         ("short-2", "Otter", "Delta", "teal", False, 5, 14),
         ("short-3", "Lynx", "Ridge", "violet", False, 4, 25),
         ("long-1", "Falcon", "Harbor", "crimson", True, 3, 10),
         ("long-2", "Badger", "Summit", "olive", True, 6, 18),
         ("long-3", "Marten", "Canyon", "indigo", True, 4, 30)]


def context(words: int) -> str:
    text = Path(ROOT, "README.md").read_text(encoding="utf-8").split()
    return " ".join(text[:words])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--context-words", type=int, default=650)
    a = ap.parse_args()
    ctx = context(a.context_words)
    tasks = []
    for task_id, team, division, colour, long, d_roster, d_div in SPECS:
        task = {
            "id": task_id,
            "question": (f"Which colour belongs to team {team}? First look up the roster to find the team's "
                         "division, then look up the divisions document. Answer with the colour only, one word."),
            "documents": {
                "roster": f"Team {team} belongs to the {division} division. Other teams are listed elsewhere.",
                "divisions": f"The {division} division uses the colour {colour}. Every other division uses grey.",
            },
            "tool_delays_s": {"roster": d_roster, "divisions": d_div},
            "gold_answer": colour,
        }
        if long:
            task["context"] = ctx
        tasks.append(task)
    a.out.write_text(json.dumps(tasks, indent=2) + "\n", encoding="utf-8")
    print(a.out)


if __name__ == "__main__":
    main()
