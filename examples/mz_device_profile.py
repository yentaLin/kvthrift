"""One-time device profile (mzCache: examples/mz_device_profile).

    python examples/mz_device_profile.py --model mlx-community/Llama-3.1-8B-Instruct-4bit

Writes --io-mib MiB to the store directory, deletes it, and saves the profile next to the
KV store.  The engine loads this file at start-up (and runs a shorter version if it is missing).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mlx_lm import load

from engine.engine import resolve_model_path
from engine.profile import profile_path, run_device_profile, save_profile
from engine.weights import WeightManager

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
ap.add_argument("--store-dir", default=".mzmac_store")
ap.add_argument("--starts", type=int, nargs="+", default=[0, 256, 768, 1536])
ap.add_argument("--io-mib", type=int, default=256)
ap.add_argument("--reps", type=int, default=3)
a = ap.parse_args()

os.makedirs(a.store_dir, exist_ok=True)
model, _ = load(a.model)
args = model.args
dim = getattr(args, "head_dim", None) or args.hidden_size // args.num_attention_heads
wm = WeightManager(model, resolve_model_path(a.model))
p = run_device_profile(model, a.model, args.num_key_value_heads, dim, len(model.model.layers),
                       a.store_dir, weight_file=wm.index[0][0][1] if wm.index[0] else None,
                       starts=tuple(a.starts), io_mib=a.io_mib, reps=a.reps)
path = profile_path(a.store_dir, a.model)
save_profile(path, p)
print("saved", path)
