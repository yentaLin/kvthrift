"""Agentic workload: SWE-agent trajectories replayed step by step (real.md 7.22).

Each trajectory (nebius/SWE-agent-trajectories, the shard in data/swe_agent) is one agent solving one
GitHub issue: a system prompt, the issue, then alternating LLM replies (a thought and one tool
command) and tool outputs.  Only trajectories produced by swe-agent-llama-8b are used, so reply
lengths and step rhythm are those of an 8B agent, and the Llama-3 tokenizer counts tokens exactly.

    step k   prompt = system + issue + replies 1..k-1 + tool outputs 1..k-1 (chat template, generation
             prompt), so every step extends the previous one (the KV holds the recorded replies, as in
             the WildChat replay); the engine generates min(recorded reply tokens, --gen-cap) tokens
    then     the agent waits for its tool: a delay drawn per (seed, agent, step) from the command's
             class (table TOOL_S, lognormal around the median, clipped to [0.2, 60] s, times
             --tool-delay-scale); the next step starts when the tool returns
    done     after the last recorded step (normally `submit`)

The dataset has no timestamps, so the tool delays are a model, not a measurement; the table is a
guess at how long each SWE-agent command takes on a laptop and is stated in the report.

Selection: trajectories with --min-steps..--max-steps LLM steps whose last prompt is at most
--max-tokens tokens, sorted by instance id, shuffled with --seed, the first --agents taken, at most
one per issue.  All agents start with the same SWE-agent system prompt (about 2k tokens), so their
first columns are a shared prefix, as with prefix caching in a real server.

    python -m pressure_score.agent_trace --agents 4 --seed 1        prints the chosen agents (no MLX)
"""

import argparse
import glob
import math
import os
import random
import re
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
SWE_AGENT = os.environ.get("SWE_AGENT_DIR", os.path.join(HERE, "..", "..", "data", "swe_agent", "data"))
AGENT_MODEL = "swe-agent-llama-8b"

# median seconds per command class (lognormal, sigma TOOL_SIGMA); unknown commands use "other"
TOOL_S = {
    "view": 0.3,      # open, goto, scroll_up / scroll_down, next_match, cat, ls, cd, rm
    "edit": 1.0,      # edit, create (the editor also lints the file)
    "search": 1.5,    # search_dir, search_file, find_file, find, grep
    "python": 4.0,    # run a script
    "test": 20.0,     # pytest
    "install": 25.0,  # pip
    "network": 5.0,   # wget, curl, search_github
    "submit": 0.0,
    "other": 1.5,
}
CLASS = {**{c: "view" for c in ("open", "goto", "scroll_up", "scroll_down", "next_match", "cat", "ls", "cd", "rm")},
         **{c: "edit" for c in ("edit", "create")},
         **{c: "search" for c in ("search_dir", "search_file", "find_file", "find", "grep")},
         "python": "python", "python3": "python", "pytest": "test", "pip": "install",
         **{c: "network" for c in ("wget", "curl", "search_github")}, "submit": "submit"}
TOOL_SIGMA = 0.5
TOOL_MIN_S, TOOL_MAX_S = 0.2, 60.0


def command_of(reply: str) -> str:
    """The tool command of an SWE-agent reply: first word of its last fenced block."""
    blocks = re.findall(r"```[^\n`]*\n?(.*?)```", reply or "", re.S)
    if not blocks or not blocks[-1].strip():
        return "<none>"
    word = blocks[-1].strip().split()[0]
    return re.split(r"[./]", word)[0] if word not in CLASS else word


def tool_delay(cmd: str, seed: int, agent: str, step: int, scale: float = 1.0) -> float:
    cls = CLASS.get(cmd, "other")
    med = TOOL_S[cls]
    if med <= 0:
        return 0.0
    rng = random.Random(f"{seed}:{agent}:{step}")
    x = med * math.exp(rng.gauss(0.0, TOOL_SIGMA))
    return round(min(TOOL_MAX_S, max(TOOL_MIN_S, x)) * scale, 3)


@dataclass
class Agent:
    hash: str                       # "swe:<instance_id>"
    prompts: list                   # token ids of the prompt of each LLM step
    reply_tokens: list              # recorded reply length of each step (tokens)
    commands: list                  # tool command issued at each step
    delays: list = field(default_factory=list)   # tool time after each step (s); the last is 0


def to_messages(traj) -> list:
    msgs = []
    for m in traj:
        role = {"ai": "assistant"}.get(m["role"], m["role"])
        text = m.get("system_prompt") if role == "system" else m.get("text")
        msgs.append({"role": role, "content": text or ""})
    return msgs


def build(tokenizer, traj) -> tuple:
    """(prompts, reply_tokens, commands) for one trajectory."""
    msgs = to_messages(traj)
    prompts, replies, cmds = [], [], []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        ids = tokenizer.apply_chat_template(msgs[:i], add_generation_prompt=True, tokenize=True)
        ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        if prompts:
            assert ids[:len(prompts[-1])] == prompts[-1], "each step must extend the previous prompt"
        prompts.append(ids)
        replies.append(len(tokenizer.encode(m["content"], add_special_tokens=False)))
        cmds.append(command_of(m["content"]))
    return prompts, replies, cmds


def load_agents(tokenizer, n: int, seed: int, min_steps: int = 8, max_steps: int = 12, max_tokens: int = 6144,
                tool_scale: float = 1.0, path: str = SWE_AGENT, model: str = AGENT_MODEL) -> list:
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(path, "*.parquet")))
    if not files:
        raise SystemExit(f"no SWE-agent parquet in {path}")
    rows = []
    for f in files:
        t = pq.read_table(f, columns=["instance_id", "model_name", "trajectory"]).to_pandas()
        t = t[t.model_name == model]
        for iid, traj in zip(t.instance_id, t.trajectory):
            steps = sum(m["role"] == "ai" for m in traj)
            if min_steps <= steps <= max_steps:
                rows.append((iid, traj))
    rows.sort(key=lambda r: r[0])
    random.Random(seed).shuffle(rows)
    agents, seen = [], set()
    for iid, traj in rows:
        if iid in seen:                 # one trajectory per issue: two agents on one issue would share a long prefix
            continue
        prompts, replies, cmds = build(tokenizer, traj)
        if not prompts or len(prompts[-1]) > max_tokens:
            continue
        h = f"swe:{iid}"
        delays = [tool_delay(c, seed, h, k, tool_scale) for k, c in enumerate(cmds)]
        delays[-1] = 0.0
        seen.add(iid)
        agents.append(Agent(h, prompts, replies, cmds, delays))
        if len(agents) == n:
            break
    if len(agents) < n:
        raise SystemExit(f"only {len(agents)} SWE-agent trajectories match the filters")
    return agents


def add_args(ap):
    """The workload options shared by llm_load, vllm_load and run_real."""
    ap.add_argument("--workload", choices=["wildchat", "swe-agent"], default="wildchat",
                    help="swe-agent: SWE-agent trajectories replayed step by step (agent_trace.py, real.md 7.22)")
    ap.add_argument("--agents", type=int, default=4, help="swe-agent: agents run at once (all start together)")
    ap.add_argument("--agent-min-steps", type=int, default=8)
    ap.add_argument("--agent-max-steps", type=int, default=12)
    ap.add_argument("--agent-max-tokens", type=int, default=6144)
    ap.add_argument("--tool-delay-scale", type=float, default=1.0)
    ap.add_argument("--gen-cap", type=int, default=64, help="swe-agent: generate min(recorded reply, this) tokens")
    ap.add_argument("--return-model-seeds", type=int, nargs="+", default=[1, 2],
                    help="swe-agent: KVThrift's return model excludes the issues replayed under every one of these "
                         "seeds and is drawn with seed 0, so all runs share one frozen model")


def heldout_gaps(seed: int, exclude: set, scale: float = 1.0, path: str = SWE_AGENT, model: str = AGENT_MODEL) -> tuple:
    """Tool times of the trajectories NOT replayed (same model, any length): KVThrift's return model is
    fitted to these, so it never sees the test agents' own delays.  Returns (gaps, n_trajectories);
    each trajectory ends once.  The delays come from the same TOOL_S table as the test agents."""
    import pyarrow.parquet as pq
    gaps, n = [], 0
    for f in sorted(glob.glob(os.path.join(path, "*.parquet"))):
        t = pq.read_table(f, columns=["instance_id", "model_name", "trajectory"]).to_pandas()
        t = t[t.model_name == model]
        for iid, traj in zip(t.instance_id, t.trajectory):
            if iid in exclude:
                continue
            cmds = [command_of(m["text"]) for m in traj if m["role"] == "ai"]
            gaps += [tool_delay(c, seed, f"held:{iid}:{n}", k, scale) for k, c in enumerate(cmds[:-1])]
            n += 1
    return gaps, n


def workload(a, tokenizer):
    """(queue, think, gen) for --workload swe-agent: queue [(hash, prompts)], think(conv, step) = tool
    time after the step, gen(conv, step) = tokens to generate.  None for WildChat.  Writes the plan
    (agents_plan.csv next to --out: every agent's steps, tool times and tokens to generate), so the
    report can check that every planned step was served."""
    if getattr(a, "workload", "wildchat") != "swe-agent":
        return None
    agents = load_agents(tokenizer, a.agents, a.seed, a.agent_min_steps, a.agent_max_steps, a.agent_max_tokens,
                         a.tool_delay_scale)
    a._agents = agents
    if a.seed not in a.return_model_seeds:
        raise SystemExit(f"--seed {a.seed} is not in --return-model-seeds {a.return_model_seeds}: its issues "
                         "would be in the return model's fitting data")
    a._test_issues = {ag.hash[4:] for sd in a.return_model_seeds
                      for ag in (agents if sd == a.seed else
                                 load_agents(tokenizer, a.agents, sd, a.agent_min_steps, a.agent_max_steps,
                                             a.agent_max_tokens, a.tool_delay_scale))}
    gen = lambda conv, step: max(1, min(a.gen_cap, agents[conv].reply_tokens[step]))   # noqa: E731
    import csv
    with open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "agents_plan.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["conv", "agent", "planned_steps", "step", "prompt_tokens", "gen_tokens", "command", "tool_after_s"])
        for i, ag in enumerate(agents):
            for k in range(len(ag.prompts)):
                w.writerow([i, ag.hash, len(ag.prompts), k, len(ag.prompts[k]), gen(i, k), ag.commands[k], ag.delays[k]])
    return [(ag.hash, ag.prompts) for ag in agents], lambda conv, step: agents[conv].delays[step], gen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-steps", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--tool-delay-scale", type=float, default=1.0)
    ap.add_argument("--gen-cap", type=int, default=64)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    agents = load_agents(tok, a.agents, a.seed, a.min_steps, a.max_steps, a.max_tokens, a.tool_delay_scale)
    for ag in agents:
        new = [len(p) - (len(q) if q else 0) for p, q in zip(ag.prompts, [None] + ag.prompts[:-1])]
        print(f"{ag.hash}: {len(ag.prompts)} steps, {len(ag.prompts[0])} -> {len(ag.prompts[-1])} tokens, "
              f"KV {len(ag.prompts[-1]) * 0.125:.0f} MiB (8B), new tokens/step median {sorted(new)[len(new) // 2]}, "
              f"reply tokens (capped {a.gen_cap}) {sum(min(a.gen_cap, r) for r in ag.reply_tokens)}, "
              f"tool time {sum(ag.delays):.1f} s; commands {' '.join(ag.commands)}")


if __name__ == "__main__":
    main()
