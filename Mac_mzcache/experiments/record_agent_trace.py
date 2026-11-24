"""Record a local model using a deterministic document-lookup tool."""

import argparse
import heapq
import json
from pathlib import Path
import time

from .common import shared_profile


SYSTEM = (
    'You are an agent with one tool, lookup. Respond with one JSON object. '
    'To read a document use {"tool":"lookup","document":"id"}. '
    'After you have enough evidence use {"answer":"answer text"}.'
)


def action(text):
    start = text.find("{")
    if start < 0:
        raise ValueError("Agent did not produce a JSON action")
    value, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(value, dict):
        raise ValueError("Agent action must be a JSON object")
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tool-delay-s", type=float, default=0,
                    help="Optional controlled tool latency, recorded in the trace")
    ap.add_argument("--max-steps", type=int, default=4)
    ap.add_argument("--max-output", type=int, default=96)
    args = ap.parse_args()
    if min(args.max_steps, args.max_output) < 1 or args.tool_delay_s < 0:
        ap.error("Provide positive step/output limits and a nonnegative tool delay")
    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    if not isinstance(tasks, list) or not tasks:
        ap.error("The task file must contain a nonempty JSON list")
    for task in tasks:
        if (not isinstance(task.get("id"), str) or not task["id"]
                or not isinstance(task.get("question"), str) or not task["question"]
                or not isinstance(task.get("documents"), dict) or not task["documents"]
                or not all(isinstance(text, str) for text in task["documents"].values())):
            ap.error("Each task needs an id, a question and a map of document IDs to text")
    if len({task["id"] for task in tasks}) != len(tasks):
        ap.error("Task IDs must be unique")
    if args.out.exists():
        ap.error("The trace output already exists")

    import tempfile

    from mzmac import MzEngine

    profile = shared_profile(args.model)
    if profile is None:
        ap.error("Run experiments.make_profile for this model first")
    with tempfile.TemporaryDirectory(prefix="mzmac_agent_capture_") as cache:
        engine = MzEngine(args.model, store_dir=cache, profile=profile, auto_profile=False)
        steps = []
        ready = []
        tools = []
        answers = {}
        histories = {}
        data = {task["id"]: task for task in tasks}

        def ask(task_id, step_index, t):
            messages = histories[task_id]
            prompt = engine.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            result = engine.generate_from_prompt(task_id, prompt, max_tokens=args.max_output)
            steps.append({"step_id": f"{task_id}:{step_index}", "session": task_id, "t": t,
                          "prompt_token_ids": list(prompt), "output_token_ids": result.tokens})
            messages.append({"role": "assistant", "content": result.text})
            decision = action(result.text)
            if decision.get("tool") == "lookup":
                doc_id = decision.get("document")
                if not isinstance(doc_id, str) or doc_id not in data[task_id]["documents"]:
                    raise ValueError(f"{task_id}: agent requested an unknown document")
                if step_index + 1 >= args.max_steps:
                    raise RuntimeError(f"{task_id}: agent exhausted the step limit")
                return doc_id
            if not isinstance(decision.get("answer"), str):
                raise ValueError(f"{task_id}: agent response needs a lookup or an answer")
            answers[task_id] = decision["answer"]
            return None

        try:
            pending = []
            for task in tasks:
                task_id = task["id"]
                question = task["question"]
                if task.get("context"):
                    question += "\n\nContext:\n" + task["context"]
                question += "\nAvailable document IDs: " + ", ".join(task["documents"])
                histories[task_id] = [{"role": "system", "content": SYSTEM},
                                      {"role": "user", "content": question}]
                doc = ask(task_id, 0, 0)
                if doc is not None:
                    pending.append((task_id, doc))
            warm_count = len(steps)
            if not pending:
                raise RuntimeError("No task called the lookup tool during warmup")
            origin = time.monotonic()

            def dispatch(task_id, step_index, doc):
                started = time.monotonic()
                result = data[task_id]["documents"][doc]
                available_at = time.monotonic() + args.tool_delay_s
                heapq.heappush(ready, (available_at, task_id, step_index, doc, result, started))

            for task_id, doc in pending:
                dispatch(task_id, 1, doc)
            while ready:
                deadline, task_id, step_index, doc, result, started = heapq.heappop(ready)
                time.sleep(max(0, deadline - time.monotonic()))
                tools.append({"session": task_id, "step": step_index, "document": doc,
                              "started_s": started - origin, "finished_s": deadline - origin})
                retrieved = {entry["document"] for entry in tools if entry["session"] == task_id}
                remaining = sorted(set(data[task_id]["documents"]) - retrieved)
                instruction = ("If needed, you can look up another document: " + ", ".join(remaining)
                               if remaining else 'The lookup is complete. Respond now as {"answer":"..."} without another tool call.')
                histories[task_id].append({"role": "user", "content": f"Lookup result for {doc}:\n{result}\n\n{instruction}"})
                follow = ask(task_id, step_index, time.monotonic() - origin)
                if follow is not None:
                    if follow in retrieved:
                        raise RuntimeError(f"{task_id}: the agent repeated a completed lookup")
                    dispatch(task_id, step_index + 1, follow)
        finally:
            engine.close()
    with args.out.open("x", encoding="utf-8") as file:
        json.dump({"version": 1, "source": "local_lookup_agent", "model": args.model,
                   "revision": Path(engine.model_path).name, "warmup_steps": warm_count,
                   "tool_delay_s": args.tool_delay_s, "tools": tools, "answers": answers,
                   "steps": steps}, file, ensure_ascii=False)
        file.write("\n")


if __name__ == "__main__":
    main()
