# TODO

## Phase 0 — preflight + per-row validity — done (2026-10-18)
- [x] scripts/preflight.sh (harness/preflight.py): observational, never runs purge.
      Gating: git_clean, ac_power, swap used < 500 MiB, pressure == 1, requested
      model complete in HF cache (all index shards + config + tokenizer), disk > 20 GB
      on repo and $TMPDIR volumes. purge_available (`sudo -n -l`) gates only cold runs.
- [x] Bench gate: refuses to start on FAIL unless --force; forced runs get
      run_class=forced (dir suffix _FORCED, column in runs_validated.csv, summary banner).
- [x] Per-row validity (harness/validity.py): boundary Mach swapins/pageins/
      decompressions deltas + pressure at both ends of each timed region; sampled
      pressure + power with bracketing/gap coverage; cold-only purge rc + zero residency.
      valid | invalid | unknown; rows never dropped; unknown is never valid.
- [x] Fixed sampler: psutil sin/sout on macOS are file pageins/pageouts, not swap.
      Now logs Mach swapins/swapouts. (Prototype smoke run 20261007_131228 used the old
      columns and was on battery: invalid.)
- [x] tests/test_validity.py (`uv run python -m tests.test_validity`).

## Before formal Phase 1 measurements
- [ ] Clean baseline: swap used < 500 MiB and pressure == 1 (2026-10-18: 6.6 GiB swap,
      pressure 2; likely needs a reboot).
- [x] 1B smoke with cold modes: results/20261018_173243_smoke_1b_cold_FORCED
      (forced: stale swap 4.9 GiB; pressure 1, AC). 23 valid / 1 invalid (swapin=4).
      Purge rc 0 and cold residency 0 on every cold row; (a)(b)(c) passed. Plumbing OK.
- [ ] Open from smoke: cold-restore *decode* step is ~+15-20 ms vs warm/recompute
      (35-47 vs 17-20 ms), also in a cold rep with 0 pageins. Diagnose before Phase 1
      (second decode step; does mx.load mmap the KV file? GPU idle during purge?).
      Decides whether the first-decode penalty is charged to t_restore_cold.
- [ ] Open from smoke: cold kv_ready has a large fixed cost (~17 ms at N=256 vs ~25 ms
      at N=1024); load_returned_ms cold 4.5-8 ms vs warm 0.2-0.5 ms. Raw pread baseline
      should separate SSD latency from safetensors/MLX overhead.
- [ ] Interference not covered by the swap-in rule: system-wide pageins (up to 34k
      pages) and decompressions inside timed windows (compressor held ~2.9 GiB). Add
      per-process counters (getrusage ru_majflt / task_info) to tell self from others.
- [ ] HF_HUB_OFFLINE=1 works (no Hub fetch in the smoke); record it and other env vars
      in meta.json, or set it in load_model.
- [ ] Thermal state is recorded only at start (meta) and end (summary.json end_state).

## Dependencies (tracked; block only their phase)
- Phase 1 final cost model: download mlx-community/Meta-Llama-3.1-8B-Instruct-4bit and
  mlx-community/Qwen2.5-7B-Instruct-4bit (verify repo names); preflight checks shards.
- Proposal: `../docs/Proposal.pdf` is corrupted (binary bytes replaced with U+FFFD:
  header says /L 109516, file is 194889 B). Re-export to `docs/proposal.pdf`.
- Phase 1c: ../vllm-metal is on main @ 2b142a1, not the #740 branch.

## Phase 1 — cost model (spec)
- [ ] N grid 16..8192 (+16384 for 8B if no swap), raw pread baseline, 8-bit KV
      (introspect mlx_lm quantized cache), median + p90, interleaved order.
- [ ] analysis/phase1_costmodel.py: fits, R^2, crossover N*, costmodel.json.
      Must read runs_validated.csv and exclude run_class != formal and validity != valid.

## Phase 1b — paged simulation mode
- [ ] Split the KV of N tokens into blocks of the vllm-metal block size
      (16 tokens: kernel block_size in vllm_metal/attention; confirm the runtime value
      in `model_runner._paged_block_size` for each model before running).
- [ ] Layout A: one file, read each block with `os.preadv` at its offset.
- [ ] Layout B: one file per block.
- [ ] Both cold (purge + mincore == 0 on all files) and warm; sequential vs shuffled
      block order. Charge every file to WriteBudget; N=1024 / 16 = 64 files per layout.
- [ ] Assert (b) on the rebuilt cache.
