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

## Next steps — order (decided 2026-10-25)
1. Controlled memory-pressure experiment — implemented 2026-10-25
   (docs/D1_pressure_design.md; harness/hog.py, bench/pressure_recompute_vs_restore.py,
   analysis/pressure.py, tests/test_pressure.py). 1B plumbing OK. Open: restore_natural
   mixes page-cache ageing with the post-sleep idle penalty (design doc section 13);
   then calibration + L0/L1/L2 x wired {0, max_recommended} on 8B (user-launched).
   Original note: H2 asks how
   pressure changes recompute vs restore, but the validity rules drop every row with
   pressure != 1 or swap-ins, so idle-machine rows cannot answer it. Pressure must be an
   independent variable (e.g. a separate non-MLX process that allocates and touches
   memory to hold a target pressure level), with swap/pressure measured per row rather
   than used to invalidate. Design to be agreed before implementing (rule 7).
2. 8B FP16 sweep (idle baseline): N 16 64 128 256 512 1024 2048, 5 reps. Ready since
   b904a7d (shuffled order, per-row thermal); needs a clean machine (reboot, preflight
   with --cold). Serves as the baseline the pressure runs are compared against.
3. Phase 1b paged simulation + measured KV write cost (not only reference-pass info).
4. Phase 1 remainder: N up to 8192, 8-bit KV, Qwen2.5-7B.
Implemented 2026-10-25 on branch impl-remaining (all section-8 defaults): Phase 1
extra modes (recompute_last, raw_warm/raw_cold), --kv-bits, --long-n/--long-reps and
segmented cost-model fits; bench/phase1b_paged_restore.py (+ harness/paged_io.py);
bench/phase1c_vllm_ttft.py; bench/phase2_h1_victim.py (hog touch latency);
bench/phase3_mlx_memory.py (F1, F2); bench/phase3_f3_pressure_events.py +
tools/pressure_events.swift; analysis/h3_reuse.py. MLX-free tests pass; 1B plumbing
pending until the pressure runs are done (design doc section 10).
Designs for everything after the pressure experiment (Phase 1 remainder, 1b, 1c on
vllm-metal main's native offload, Phase 2 H1, Phase 3 F1-F3, Phase 4 H3) and the
proposed run order: docs/D1_remaining_design.md (draft 2026-10-25, awaiting
confirmation of section 8). Note: vllm-metal main already ships native KV offload
(host pool + fs tier, buffered I/O, one file per chunk), so Phase 1c no longer needs #740.

## Before formal Phase 1 measurements
- [ ] Clean baseline: swap used < 500 MiB and pressure == 1 (2026-10-18: 6.6 GiB swap,
      pressure 2; likely needs a reboot).
- [x] 1B smoke with cold modes: results/20261018_173243_smoke_1b_cold_FORCED
      (forced: stale swap 4.9 GiB; pressure 1, AC). 23 valid / 1 invalid (swapin=4).
      Purge rc 0 and cold residency 0 on every cold row; (a)(b)(c) passed. Plumbing OK.
- [ ] Open from smoke: cold-restore *decode* step is ~+15-20 ms vs warm/recompute
      (35-47 vs 17-20 ms), also in a cold rep with 0 pageins. Diagnose before Phase 1.
      Decides whether the first-decode penalty is charged to t_restore_cold.
  - [x] bench/diag_cold_decode.py (recompute / warm / cold / warm_idle; load, kv_eval,
        decode1, decode2, e2e to first host token; process faults per phase; lsof probe).
  - [x] Non-cold run results/20261018_184910_diag_cold_decode_FORCED (9/9 valid):
        MLX does not mmap the KV file (lsof: fd open while lazy, nothing held after
        eval) -> decode cannot read the KV file. warm decode1 16.6 ms, warm_idle (600 ms
        sleep) 19.2-20.8 ms (+~3 ms), decode2 14.0-14.9 ms in every mode (penalty is
        first-step only). Recompute decode1 20.0-21.5 ms (+~4 ms vs warm), unexplained.
  - [x] Cold diagnostic results/20261018_193546_diag_cold_decode_FORCED (12/12 valid):
        cold decode1 30.8-34.6 ms vs warm_idle (idle = that rep's purge_ms) 20.0-22.3 ms
        and warm 18.5 ms; decode2 13.9-14.6 ms. Process major faults in cold decode1
        102-110 (0 in other modes). Supports a first-use penalty beyond the matched idle
        effect. CLOSED (2026-10-18). Condition is named cold_after_global_purge.
  - Caveats kept, not investigated: which files the decode1 major faults touch (no
    attribution without evidence); recompute decode1 ~+2-4 ms vs warm; rep 1 of the
    cold diagnostic had recompute 430 ms / warm decode1 27 ms while all rules passed.
- [x] Phase 1 caveat resolved as documented + recorded (not moved): for N < 256 (16, 64,
      128) only restore expands the cache in decode1 (inside decode1_ms / e2e); recompute
      pays padding inside kv_ready_ms. e2e_first_token_ms is the like-for-like metric.
- [x] Phase 1 bench uses harness.measure (shared with the diagnostic): fixed tok1/tok2
      continuation, e2e_first_token_ms + kv_ready_ms + load/kv_eval/decode1/decode2
      breakdown, per-phase process faults, condition labels, prep_ok (warm residency 1.0,
      cold residency 0 + purge rc 0). Summaries: median/p90 of per-row values.
      Verified non-cold: results/*_phase1_timing_check_FORCED (rows invalid: pressure 2).
- [x] Pilot 1: results/20261019_144324_pilot_8b_16bit_exploratory_FORCED (forced:
      swap 6.2 GiB, pressure 2 at preflight). Llama-3.1-8B-Instruct-4bit @ 90215b22,
      KV float16, 128 KiB/token. 10 valid / 14 invalid: all 12 recompute rows invalid
      (swap-ins in 2.2-8.2 s windows), 2/12 restore rows invalid (0.16-0.24 s windows).
      Validity differences reflect window length x background swap-in rate
      (82-288 pages/s system-wide, also outside our windows); not a speed result.
      Swap grew ~6.0 -> 8.8 GiB before the sampler started (model load) and +1.16 GiB
      swapouts during the reference pass (pressure 4); none during timed rows except
      the last. mlx_peak constant across reps (no growth). Verdict: insufficient
      environmental headroom; no harness retention found.
- [x] Sampler now starts before the model load (meta.model_load_window_ns) and logs
      pid_footprint (phys_footprint: includes Metal buffers; pid_rss does not),
      pid_pageins, pid_diskio_read. Timed path unchanged.
- [x] Pilot r3 (formal): results/20261019_231936_pilot_8b_16bit_clean_r3 — preflight
      passed, 24/24 valid, assertions passed, no swap activity. Kept unchanged.
- [x] Cost-model sweep prepared (2026-10-19): per-row kv_capacity_ready/_end and
      decode1_expands_cache + assertion (d); meta.kvcache, meta.n_order,
      meta.logits_policy. Timed path unchanged. 1B grid check
      results/20261019_234028_grid_1b_check_FORCED: 14/14 valid, (d) holds.
- [x] analysis/phase1_costmodel.py + tests/test_costmodel.py (synthetic recovery,
      guards, no extrapolation).
- [ ] Run the 8B FP16 sweep: N 16 64 128 256 512 1024 2048, 5 reps (user-launched),
      then `python -m analysis.phase1_costmodel <run>` and `python -m analysis.paper <run>`.
- [x] analysis/paper.py (2026-10-20): paper_figures/ with latency (single/double,
      log/linear), compact memory timeline, captions.md (+ validity table). Validated on
      r3: counts/medians match runs_validated.csv and summary.json; r3 source checksums
      unchanged. tests/test_paper.py. .DS_Store now gitignored (it failed git_clean).
- [ ] Pilot 2 ran: results/20261019_150428_pilot_8b_16bit_exploratory_r2_FORCED
      (report + figures generated; first run with pid_footprint and sampled model load).
      Not yet analyzed.
- [x] docs/D1_methodology.md (Traditional Chinese): scope, setup, modes, timing
      boundaries, order, preflight/validity/prep_ok/run_class, counters, global purge,
      limitations.
- [x] analysis/report.py: `uv run python -m analysis.report results/<run_dir>` writes
      report.md + figures/{A_e2e_first_token,B_memory_timeseries,C_validity_counts}.png.
      Standard analysis step after every run. Rejects pre-7422d3f schemas.
- [x] Decided 2026-10-19: keep whole-prompt logits for Phase 1; cost model describes this
      implementation, engine validation pending. Original note: prefill computes lm_head
      logits for all N positions and the `last` slice keeps the (1, N, vocab) buffer
      alive through decode1/decode2 in recompute rows (~263 MB fp16 at N=1024 for 8B;
      freed at row end by clear_cache). Restricting to last-token logits would cut
      recompute cost by an estimated ~6-7% of prefill FLOPs at N=1024 (not measured).
      Unchanged until decided.
- [ ] Recompute windows (2-8 s; ~60+ s at N=8192) will rarely be swap-in-free while
      other apps hold multi-GB compressed/swapped memory. Needs headroom (quit apps /
      reboot), not a rule change.
- [ ] Open from smoke: cold kv_ready has a large fixed cost (~17 ms at N=256 vs ~25 ms
      at N=1024); load_returned_ms cold 4.5-8 ms vs warm 0.2-0.5 ms. Raw pread baseline
      should separate SSD latency from safetensors/MLX overhead.
- [ ] Interference not covered by the swap-in rule: system-wide pageins (up to 34k
      pages) and decompressions inside timed windows (compressor held ~2.9 GiB). Add
      per-process counters (getrusage ru_majflt / task_info) to tell self from others.
- [x] meta.json records an explicit env allowlist (HF_HUB_OFFLINE, HF caches, MLX_* names
      read by libmlx 0.32.1, ...); never the whole environment.
- [x] Thermal per row (2026-10-24): thermal_{pressure,state}_{start,end} outside the timed
      region (OS thermal pressure level via notify, NSProcessInfo.thermalState) and in the
      10 Hz sampler; summary counts rows above nominal. Recorded, not a validity rule.
- [x] Mode order shuffled per (N, rep) by default (2026-10-24), random.Random(--seed),
      meta.mode_orders + order_in_rep; --mode-order fixed reproduces earlier runs.

## Dependencies (tracked; block only their phase)
- Phase 1 final cost model: download mlx-community/Meta-Llama-3.1-8B-Instruct-4bit and
  mlx-community/Qwen2.5-7B-Instruct-4bit (verify repo names); preflight checks shards.
- Proposal: `../docs/Proposal.pdf` is corrupted (binary bytes replaced with U+FFFD:
  header says /L 109516, file is 194889 B). Re-export to `docs/proposal.pdf`.
- Phase 1c: ../vllm-metal is on main @ 2b142a1, not the #740 branch.

## Phase 1 — cost model (spec)
- [ ] N grid 16..8192 (+16384 for 8B if no swap), raw pread baseline, 8-bit KV
      (introspect mlx_lm quantized cache), median + p90, interleaved order.
- [x] analysis/phase1_costmodel.py: fits, R^2, MAE, residuals, flags, observed vs
      interpolated crossover (no extrapolation), costmodel.json/.md, figures D/E/F.

## Phase 1b — paged simulation mode
- [ ] Split the KV of N tokens into blocks of the vllm-metal block size
      (16 tokens: kernel block_size in vllm_metal/attention; confirm the runtime value
      in `model_runner._paged_block_size` for each model before running).
- [ ] Layout A: one file, read each block with `os.preadv` at its offset.
- [ ] Layout B: one file per block.
- [ ] Both cold (purge + mincore == 0 on all files) and warm; sequential vs shuffled
      block order. Charge every file to WriteBudget; N=1024 / 16 = 64 files per layout.
- [ ] Assert (b) on the rebuilt cache.
