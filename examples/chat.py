"""Interactive chat with the swap ladder (mzCache: examples/mz_chat).

    python examples/chat.py [--model REPO] [--q8] [--weights]

Commands:  /out R    swap this conversation out until resident/full <= R  (e.g. /out 0.5)
           /table    print the state table      /mem   memory counters
           /new ID   switch to another conversation     /quit
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from engine import MacKVEngine

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
ap.add_argument("--store-dir", default=".kvthrift_store")
ap.add_argument("--q8", action="store_true", help="enable the Compressed state (lossy)")
ap.add_argument("--weights", action="store_true", help="also unload weight layers")
ap.add_argument("--max-tokens", type=int, default=200)
a = ap.parse_args()

eng = MacKVEngine(a.model, store_dir=a.store_dir, compression="q8" if a.q8 else "none",
               manage_weights=a.weights, verbose=True)
cid = "chat-1"
MiB = 2**20
while True:
    try:
        line = input(f"[{cid}] > ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not line:
        continue
    if line == "/quit":
        break
    if line.startswith("/new"):
        cid = line.split(maxsplit=1)[1] if " " in line else f"chat-{len(eng.kv.contexts) + 1}"
    elif line == "/table":
        print(eng.state_table(cid) if cid in eng.kv.contexts else "(empty)")
    elif line == "/mem":
        print({k: f"{v / MiB:.1f} MiB" for k, v in eng.memory().items()})
    elif line.startswith("/out"):
        if cid not in eng.kv.contexts:
            print("(empty)")
            continue
        ratio, st = eng.core.swapout(eng.kv.contexts[cid], float(line.split()[1]))
        print(f"ratio {ratio:.2f}: freed {st.freed_bytes / MiB:.1f} MiB, wrote {st.written_bytes / MiB:.1f} MiB, "
              f"stored {st.stored}+{st.stored_clean} clean, compressed {st.compressed}, weight layers {st.unloaded_layers}")
    else:
        r = eng.chat(cid, line, max_tokens=a.max_tokens)
        s = r.swapin
        print(r.text)
        print(f"  [TTFT {r.ttft_s * 1e3:.0f} ms: stall {s.stall_s * 1e3:.0f}, assemble {s.assemble_s * 1e3:.0f}, "
              f"compute {s.compute_s * 1e3:.0f} | restored {s.restored_cells}, decompressed {s.decompressed_cells}, "
              f"weight layers {s.reloaded_layers}, recomputed {s.recomputed_tokens} tok, prefilled {s.prefilled_tokens} tok]")
eng.close()
