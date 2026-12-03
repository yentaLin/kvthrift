"""Measure the device profile several times and save the median as the shared profile.

    python -m benchmarks.sim.device_profile [--model REPO] [--runs 5]

Writes about 5 x 128 MiB to a temporary directory and deletes it.
"""

import argparse
import os
import shutil
import statistics
import tempfile

from mlx_lm import load

from engine.engine import resolve_model_path
from engine.profile import DeviceProfile, run_device_profile, save_profile
from engine.weights import WeightManager

from .common import PROFILES, env_note

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    model, _ = load(a.model)
    args = model.args
    dim = getattr(args, "head_dim", None) or args.hidden_size // args.num_attention_heads
    wm = WeightManager(model, resolve_model_path(a.model))
    tmp = tempfile.mkdtemp(prefix="kvthrift_profile_")
    print("machine state:", env_note())
    runs = [run_device_profile(model, a.model, args.num_key_value_heads, dim, len(model.model.layers), tmp,
                               weight_file=wm.index[0][0][1], starts=(0, 256, 768, 1536), io_mib=128, reps=2, verbose=False)
            for _ in range(a.runs)]
    shutil.rmtree(tmp, ignore_errors=True)
    keys = ["alpha", "beta", "read_bps", "write_bps", "decomp_bps", "comp_bps", "weight_read_bps"]
    med = DeviceProfile(model=a.model, measured=True, measured_at=runs[-1].measured_at,
                        **{k: statistics.median(getattr(r, k) for r in runs) for k in keys})
    for k in keys:
        v = [getattr(r, k) for r in runs]
        print(f"{k:16s} median {statistics.median(v):.4g}   min {min(v):.4g}   max {max(v):.4g}   (max/min {max(v) / min(v):.2f})")
    os.makedirs(PROFILES, exist_ok=True)
    path = os.path.join(PROFILES, f"device_profile_{a.model.split('/')[-1]}.json")
    save_profile(path, med)
    print("saved", path)


if __name__ == "__main__":
    main()
