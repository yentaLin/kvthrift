# Experiment 1: defining the pressure score

> **Current status (2026-11-30).** This folder started as the study of how to define a memory-pressure score, and that is what this README documents. The work has since moved on: the method is now **Watermark + KVThrift** (release the MiB shortfall below a watermark at safe points; score each KV column to store or drop it), described in [METHOD.md](METHOD.md). Every later design, pre-registered criterion and result, including the pressure-relief experiment, is in [real.md](real.md) (sections 7.1–7.21). The main signal finding still stands: `avail = free + inactive` gave the earliest warning (9 of 28 slowdowns flagged ≥ 2 s ahead).

This folder records the experiments on how to define the pressure score: designs, decisions and a log of every run. The code lives here; each run writes `results/<UTC time>_<name>/` (with `meta.json` and CSVs).

## Why redo it

The current score (`mzmac/thrift/pressure.py`) uses hand-set denominators and weights:

| Term | Current formula | Source |
|---|---|---|
| swap-out | `min(1, swapout / 8 MiB/s)` | hand-set |
| compression | `0.6 × min(1, compress / 20000 pages/s)` | hand-set |
| decompression | `0.8 × min(1, decompress / 8000 pages/s)` | a guess from one dry run |
| level | normal 0, warning 0.5 (0.7 when flow ≥ 0.3), critical 1 | hand-set |
| avail | `0.6 × min(1, 2 × max(0, (0.08 − avail) / 0.08))` | hand-set |
| background page-in | `max(min(1, foreground/200), 0.6 × min(1, others/2000))` | code comment: not calibrated |
| thresholds | start 0.6, stop 0.3 | hand-set |

Counter-evidence: in `Mac_mzcache/results/exp9_signal_dryrun.csv` (a baseline period with no load), the machine sat at warning, compression ran at 0–25,900 pages/s and decompression at 480–10,900 pages/s, and the score stayed at 0.7, above the 0.6 start threshold. In other words, an idle machine already triggers release.

Note: `comp_bps` / `decomp_bps` in the device profile (8B: 1.02 / 2.63 GB/s) are the speeds of **our own q8 kernel**, used for the policy's restore cost. They are unrelated to the macOS compressor page rates in the score.

## New definition

At time t, use the current (and recent) signals x_t to predict whether another program will be slowed down in the next T seconds:

    H_t = 1  if the victim program is harmed in (t, t+T], else 0
    score_t = P(H_t = 1 | x_t)

- **At run time** the future is unknown, so the score is a prediction.
- **In an experiment** it is known: the victim program logs its latency every second, so every time point can be labelled H_t afterwards. Fitting "signals at t" to "harm after t" is supervised learning, just as a weather forecast fits past observations to "will it rain tomorrow".
- **Harm**: how much the victim program is "stalled waiting for memory", above a threshold. This follows the idea of Linux PSI (pressure stall information), which defines pressure as the time programs are stalled on memory. macOS has no PSI, so a victim program measures it from outside. The exact threshold (e.g. 1 s p99 access latency > k × its own baseline, or > s ms stalled per second) is decided in 1a.

## Measurements (none need sudo)

| Signal | Source | Unit |
|---|---|---|
| level | `sysctl kern.memorystatus_vm_pressure_level` | 1 / 2 / 4 |
| swap-out, compression, decompression | cumulative `host_statistics64` counters, differenced | pages/s (1 page = 16 KiB) |
| avail | `(free + inactive) × page size / total memory` (fixed 2026-11-27: speculative was added before, but it is already counted in free) | fraction |
| swap used | `sysctl vm.swapusage` | bytes |
| per-process page-in | `proc_pid_rusage` (only processes of the same user are visible) | per second |
| the victim itself | access latency, its own compressed bytes (`task_vm_info`) | µs, bytes |

Runs record **raw values** only; the old formula is computed at analysis time as a comparison and is never fitted.

## Sub-experiments

- **1a**: how well, and how early, each signal predicts "harm in the next T seconds"; fit a probability model on the control group (stress-ng + a timing program) and validate on real workloads (WildChat replay, compiling an open-source project + Speedometer 3). See [1a_design.md](1a_design.md). The first real-workload version (our MLX 8B engine serving public WildChat conversations) is in [real.md](real.md).
- **1b**: use the 1a probabilities to choose start / stop thresholds, how many consecutive samples are needed and the sampling rate; choose T at the same time.
- **1c**: when other programs' page-ins become visible (the victim's memory being compressed vs swapped).

## Code and how to run it (control group)

| File | Role |
|---|---|
| `sampler.py` | records the raw system counters every 0.25 s (the only program that reads `host_statistics64` on a schedule) |
| `victim.py` | timing program: records the latency of every memory access |
| `pressure.py` | starts / stops the pressure processes by shape (step, ramp, burst, saw, cpu, none) |
| `hog.py` | incompressible pressure: each instance fills 256 MiB with random data, then idles (`--method random`, the default) |
| `run_control.py` | one run (about 105 s): preflight checks, three phases, safety stops, `meta.json` |
| `labels.py`, `features.py` | labels (first slowdown) and features (rates, levels, changes, two versions of the old score) |
| `dataset.py`, `evaluate.py` | load all runs; validation split by whole run; early-warning rate at decision points |
| `analyze.py` | five analyses, old vs new comparison, the final formula, figures (each figure has a CSV next to it) |

Tests: `python -m tests.test_pressure_score` (no model needed, about 2 s).

All commands run from `prototype/`, with Python at `../.venv/bin/python`.

1. **Prepare**: plug in power, reboot, open only Terminal. Runs that start with more than 1 GiB of swap are marked invalid.
2. **First run (check the procedure and the pressure level)**:

       ../.venv/bin/python -m pressure_score.run_control --shape ramp --method random --target-frac 1.0 --victim-mib 1024 --victim-data mixed --rep 1

   Check `fig_timeline`: pressure rises, the victim slows down, and no safety stop ends the run early. If the victim never slows down, raise `--target-frac`; if the run is stopped too early, lower it.
3. **Controls** (2 runs each per day): `--shape none` and `--shape cpu`.
4. **All combinations**: 4 shapes × 2 pressure data × 2 victim sizes × 2 victim data × 3 reps, about 105 s each.
   **Run them in order automatically** (recommended since 2026-11-27):

       ../.venv/bin/python -m pressure_score.run_batch --dry-run     # show the plan and progress
       ../.venv/bin/python -m pressure_score.run_batch               # start / resume

   The plan has 35 runs (main: random × 4 shapes × victim mixed / random × 3; controls: none, cpu and random f0.8, 3 each; lfsr32 step f1.2, 2), interleaved in a fixed random order; combinations that already have a valid result are skipped. Before each run: if swap exceeds 4 GiB it stops and asks you to reboot, and the same command resumes where it stopped after the reboot; it also stops when not on AC power. It waits 15 s between runs so the machine settles. Ctrl-C stops the current run cleanly.
5. **Analysis** (can be run at any time on the runs so far):

       ../.venv/bin/python -m pressure_score.analyze pressure_score/results

Note: the root `.gitignore` ignores every `results/` folder, so runs are not in git by default; use `git add -f` to keep them. (The runs of this project have been committed this way.)

## Confirmation round (from 2026-11-28)

Design in [confirm.md](confirm.md). The first batch counts only as exploratory: the batch runner relaxed its validity threshold to 4 GiB, and the same data was used to choose signals and to evaluate them. So the formulas and rules are first frozen in `frozen/candidates.json`; new data is only scored, never refitted. The primary candidate is the equal-weight Z4 (S1: the z-scores of avail, free, and free's 1 s and 3 s changes, averaged with no fitted weights); secondary candidates are Z6 and three logistic scores (S2–S5); the avail-only logistic score (B_avail) is the H1b baseline (revised twice on 2026-11-28, reasons in section 2 of confirm.md).

```
python -m pressure_score.freeze --check
python -m pressure_score.run_batch --plan stage0
python -m pressure_score.stage0
python -m pressure_score.run_batch --plan confirm --sudden-frac F --gradual-frac G
python -m pressure_score.confirm
```

## Run log

| Date | Runs | Commit | Result | Notes |
|---|---|---|---|---|
| 2026-11-27 | ramp × zero-one × f1.0 × 1024 mixed (two runs), none, cpu | ac6dcb7 | All four valid (swap 0 at start). zero-one took 7.4 / 10 GB yet stayed at level 1 with swap-out 0: the data compresses to almost nothing, so there is effectively no pressure. The victim's 1 GB was almost fully compressed, but its p99 *dropped* during pressure; the only "first slowdown" came at 80 s, when the pressure was released (heavy decompression). In the cpu control the victim's p99 fell from about 12 µs to 0.6 µs (presumably the CPU holding a high clock) | Not usable for choosing signals: only 2 events, neither during pressure. Next: calibrate the pressure level with lfsr32; the harm definition needs an absolute floor (µs-level p99 varies 20× with the CPU clock) |
| 2026-11-27 | ramp × lfsr32 × f0.8 / 1.0 / 1.2 × 1024 mixed | c176f4e | All three valid. stress-ng took 5.7 / 9.6 / 11.4 GB; level 1 throughout, swap-out 0. At the end of pressure the compressor held 5.2 / 9.8 / 12.0 GB in 2.1 / 3.6 / 4.2 GB (about 2.4–2.8×; zero-one was 3.5–5.2×): **lfsr32 is compressible too**, since consecutive LFSR outputs are very regular. The victim's 1 GB was almost fully compressed, but no 1 s window had p99 above 500 µs and no second stalled more than 5 ms; the slowest single access was 0.4 / 1.6 / 2.8 ms, growing with pressure. Recovery p99 was about 52 µs (about 4× baseline), the cost of decompressing on every access. free fell to 0.4% while avail (free + inactive) stayed at 0.31–0.37, far above the old formula's 0.08 | On this M1, compressible pressure barely harms other programs. Real harm needs incompressible pressure that leaves the system no choice but to swap. Next: add an incompressible pressure generator; decide the swap writes allowed per run; add an absolute floor to the harm definition |
| 2026-11-27 | ramp × random × f0.8 / 1.0 / 1.2 × 1024 mixed | e979280 | f0.8 and f1.0 valid; f1.2 invalid because it started with 1130 MiB of swap (left by f1.0). f1.0 and f1.2 were safety-stopped at 53.5 / 44.8 s into pressure when cumulative swap-out exceeded 1 GiB. **First real harm**: in f1.0, 17% of the 1 s windows during pressure had p99 > 1 ms, and p99 was about 1.4 ms throughout recovery (the victim's pages had been swapped out). f0.8 had no swap and no window above 1 ms. Order of events in f1.0: 30–45 s free falls from 0.28 to 0.07 → 50 s free bottoms out (0.005), compression starts, old score 0.23 → 52 s compression at 113k pages/s, old score 0.6 → **54 s the victim slows down**, only then level 2 → 55–56 s swap-out starts. The victim's own page-ins stayed 0 throughout (swap-ins go through the compressor and do not count as page-ins, as 1c assumed). The compression-ratio feature is distorted by swap: swapped-out compressed segments still count in the compressor's raw page count, so the ratio jumps to 7–13× | The relative threshold (k = 5) also found 2 "first slowdowns" (decompression-level slowdowns) in f0.8, which had no window above 1 ms; an absolute threshold is recommended. Next: decide the harm definition and how to handle leftover swap |
| 2026-11-28 | Batch of 31 runs (random × step / ramp / burst / saw × victim mixed / random × 3; none, cpu, random f0.8, 3 each; lfsr32 step f1.2, 2), 41 runs with the earlier ones | c53912e | 40 valid. Analyses `20261128T020049Z_1a_analysis` (harm = 1 s p99 > 1 ms, 31 events) and `20261128T020133Z_1a_analysis` (relative 5×, 45 events). **Absolute threshold**: nested-validation early-warning rate 29% (9% false alarms), old score 9.7% (5% false alarms); by shape ramp 44%, saw 67%, burst 17%, step 0% (step / burst cause slowdowns about 2 s after pressure starts, so the decision point 2 s earlier has no pressure yet). free was selected in all 6 outer folds and is the only signal whose removal lowers the warning rate (−0.10); avail and free correlate at 0.90; level and swap-out have AUC 0.29 (they appear after the harm); compression and decompression have AUC < 0.5, and removing compression raises the warning rate. none and cpu had no events and no false alarms. **Relative threshold**: a different signal set in every fold, AUC about 0.55. lfsr32 step (sudden compressible pressure) also caused brief harm after about 1 s. **SSD**: the 41 runs wrote 57.9 GiB of swap in total; step / burst wrote 3.5–5 GB per run, above the 1 GiB limit (the stop was too slow, fixed in 4ec0591; under sudden pressure the runner itself stalls, delaying its checks) | The core of the old formula (flow rates) is useless or harmful for prediction; free is the only consistently important signal, but its predictive power is limited. swap_used and comp_ratio may be affected by swap left from earlier runs and should be redone without it |
| 2026-11-28 | Reanalysis (no new runs): `20261128T172502Z_1a_avail_plus_x`, `20261128T173236Z_1a_deck_recheck` | 2942aa5 | The numbers in the previous row used labels from before c629a30. Data after a safety stop no longer counts: events 31 → 28 (all 3 removed events came after a safety stop and none had been caught), avail alone 9/28 with 10.7% held-out false alarms (was 4.8%). avail + X: avail + free 11/28, 8.3% false alarms; avail + compressor 9/28, 4.6%; avail + swap_used 9/28, 13.1%. In the removal test, no signal's removal makes things worse any more (all 11 together give only 8/28: overfitting). Recomputing with the old labels exactly reproduces the numbers in the group's slides | Confirmation-round candidates changed to avail + free (primary), avail + compressor and avail + free + compressor (secondary); avail alone becomes the baseline |
| 2026-11-28 | Stage 0, 12 runs (4 shapes × 0.7 / 0.8 / 0.9), analysis `20261128T181914Z_1a_stage0` | b4d5373 | Gradual group: 0.8 qualifies (ramp 649 MiB, slowdown at 45 s; saw 0 MiB, 2 slowdowns). Sudden group: by the rule, no pressure level qualifies: step qualifies only at 0.8; burst 0.8 wrote 1137 MiB and was safety-stopped at 23.8 s (slowdown already at 2.2 s), qualifying only at 0.9. The pressure level varies with the memory available before pressure (burst 0.9 started only 25 instances) | The sudden group also uses 0.8; the reason for departing from the rule is in confirm.md 3.1 |
| 2026-11-28 | Reanalysis (no new runs): equal-weight z-scores `20261128T194434Z_1a_simple_score` | 9f1e987 | On held-out shapes: Z4 (avail, free, free's 1 s and 3 s changes) 9/28, 4.4% false alarms; Z6 (6 features) 11/28, 6.2%; logistic avail + free 11/28, 8.3%; levels only 1/28; rates only 10/28, 15.8%. Z4 has about 2–3% false alarms on ramp and saw. Z4 does not drop to 0 after free runs out | Primary candidate changed to Z4; the logistic version becomes secondary (S3) |
| 2026-11-28 | Real workload, round 2: the MiB-deficit rule on 8B serving WildChat, ABBA, 4 runs (none / deficit × seed 1, 2), an idle-then-return victim; analysis `20261128T221322Z_1a_policy_compare` | 8a47a3b | Seconds below F + R in the common window 34.8 → 3.8 and 25.5 → 0.3; swap written 1036 → 0 and 1038 → 0 MiB; median first-token latency +1.7% and +2.9%; SSD writes 3.2 / 3.0 GiB; no recompute. Both runs without the rule hit the swap limit at 128–146 s; the seed 1 run with the rule ran the full 485 s without swap. The victim was not harmed in either case | Meets the criteria pre-registered in real.md section 6; whether other programs actually get faster is not yet shown |
