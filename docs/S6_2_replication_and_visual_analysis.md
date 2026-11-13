# S6.2 — Independent IBM Quantum repetitions and visual analysis

**Research program:** QPO Master Workflow · Stage S6.2 (after the first S6 hardware job, before S7)

**Paper:** *Benchmarking QAOA for Cash-Aware Portfolio Rebalancing on Real Quantum Hardware*

**Purpose:** Determine whether the S6 finding — a shallower QAOA circuit outperformed the deeper circuit on an IBM QPU despite the opposite ranking in noiseless simulation — reproduces across independent **IBM jobs** and time windows.

This is *not* an attempt to prove quantum advantage. Classical exact enumeration and simulated annealing are stronger and cheaper for our eight-bit portfolio.

## A. What has already been observed (baseline S6)

| Setting | Main QAOA p=1 | Main QAOA p=2 |
|---|---:|---:|
| Scenario | L3_T0.001 | L3_T0.001 |
| Ideal P(exact optimum) | 37.20% | 40.52% |
| IBM QPU exact-optimum hits | 187 / 1,024 | 98 / 1,024 |
| IBM QPU P(exact optimum) | 18.26% | 9.57% |
| Expected objective gap (monthly units) | 0.000758 | 0.000972 |
| Mean measured cash weight | 64.54% | 62.87% |
| Mean measured ETF turnover | 36.54% | 39.40% |
| Transpiled depth | 217 | 434 |
| Native two-qubit gates | 116 | 250 |

Baseline IBM job: `dbr31rhabdes73fp74kg`. The matching **scrambled-cost** controls returned 3 and 7 optimum hits, respectively, out of 1,024 shots each. The control is **not a uniform/noise-floor circuit**; it changes the Ising coefficients and therefore changes the ideal distribution.

These data come from the initial uploaded measured-summary and raw-counts CSVs. The plots below will always derive actual numbers from CSVs, not the numbers in this prose.

## B. Locked S6.2 protocol

| Element | Decision |
|---|---|
| Investment universe | U8: eight ETFs, 12.5% per selected ETF, residual risk-free cash |
| Financial snapshot | 2025-12-31, as in the original job |
| Financial scenario | `L3_T0.001` (risk aversion 3; turnover cost parameter 0.001) |
| QAOA layers | `p=1` and `p=2` |
| Parameter angles | **Freeze the S5-optimized angles**; no retraining on hardware |
| Circuits per independent job | Four: p=1 main, p=1 scrambled control, p=2 main, p=2 scrambled control |
| Shots | 1,024 **per circuit**, exactly matching the first job |
| Backend | **Same physical IBM backend as the baseline**; taken automatically from original S6 JSON |
| Transpilation | Same seed and optimization level; audit actual physical layout, compiled depth, 2Q gates and QASM hash |
| Control seed | Freeze from baseline (default baseline was 20261111) |
| New independent jobs | **Four**, yielding five jobs including baseline |
| New IBM measurement budget | 4 jobs × 4 circuits × 1,024 = **16,384 shots** (plus baseline 4,096 = 20,480) |
| QPU access | Real provider jobs only with explicit `--confirm-hardware-run`; check quota, fees and instance first |
| Dataset | Do not update or re-download S1 inputs during this experiment |

**Scheduling the repetitions:** Ideally run one additional job in each of four different time windows. Repetitions at different times allow observation of short-term changes in backend calibration and drift. They do not guarantee independence of the physical noise process. Executing all four rapidly is still four separate jobs but gives weaker evidence about time variation.

**Preregistration:** The command `init` creates a locked plan from the *existing completed S6 hardware JSON* and cannot silently overwrite it. Repetitions verify source hashes, S5 frozen angles, scenario, shots, control, and backend. Every hardware attempt has a separate receipt. When a job might have been submitted but its response failed, the runner refuses to retry the same replicate without manual inspection; **check the IBM platform and saved JSON/job ID first**.

**Important physics caveat:** Same backend, angles, transpilation seed and settings do **not** guarantee byte-for-byte identical compiled ISA circuits or identical QPU calibration. The analysis checks and warns about physical layout, 2Q count, depth and QASM changes. Document differences, or analyze those jobs separately. The IBM calibration properties are captured when available; absence is reported, not fabricated.

## C. File placement in the existing project

```
quantum-portfolio-optimization/
├── scripts/
│   ├── run_s6.py                       # existing S6 runner; DO NOT delete
│   ├── run_s6_2.py                     # NEW: repeat-plan and one-job-at-a-time runner
│   └── plot_s6_results.py              # NEW: charts from baseline + S6.2
├── docs/
│   └── S6_2_replication_and_visual_analysis.md
├── requirements-s6-analysis.txt       # NEW: plotting-only dependencies
├── results/
│   ├── S6/                             # existing and new hardware manifests/CSVs
│   └── S6_2/                           # locked plan, per-repeat receipts and figures
└── README.md                           # updated workflow section
```

**Never overwrite or delete** existing `results/S6` artifacts or your `data/` directory.

## D. Step-by-step execution in two terminals (Windows PowerShell)

Install plotting dependencies (once):

```powershell
pip install -r requirements-s6-analysis.txt
```

From the project root, create the immutable baseline-linked plan:

```powershell
python scripts/run_s6_2.py init --repetitions 4
```

This uses the most recent matching complete U8/L3_T0.001 hardware job. If you have multiple candidates, point explicitly to the *original S6 JSON* using `--baseline results/S6/<your_original_baseline>.json` during `init`.

Inspect the fixed protocol and current status:

```powershell
python scripts/run_s6_2.py status
```

**Terminal A — execution (one independent job per invocation):**

```powershell
# Inspect the exact command first. No IBM request is made.
python scripts/run_s6_2.py repeat --replicate 1 --account-name Vitor-free-ibm --dry-run

# This command intentionally submits a REAL IBM job and can use quota/incur fees.
python scripts/run_s6_2.py repeat --replicate 1 --account-name Vitor-free-ibm --confirm-hardware-run
```

On subsequent days or at different times repeat using `--replicate 2`, `--replicate 3` and `--replicate 4`. **Do not run the same index twice.** Keep the terminal output and the generated `results/S6_2/s62_replicate_XX.json` receipts. Each repeat runs the existing validated `scripts/run_s6.py` and generates its own original-style measured summary and raw counts under `results/S6/`.

**Terminal B — charts (can run during a hardware job):**

```powershell
python scripts/plot_s6_results.py --watch --refresh 20
```

This command contacts **no** IBM services. It opens independent Matplotlib figure windows, initially showing the baseline and then including any completed repeat jobs. Press `Ctrl+C` to stop. If Matplotlib has no graphical backend, PNG files are still available, but live windows require a local GUI-capable Python environment.

For a one-time (non-watching) chart session:

```powershell
python scripts/plot_s6_results.py
```

To save PNGs and CSV summaries without opening windows:

```powershell
python scripts/plot_s6_results.py --no-show
```

## E. Figures and metrics created automatically

Files will appear under `results/S6_2/figures/`:

1. `01_probability_ideal_vs_hardware.png`: ideal simulator vs main and scrambled control, with **shot-only** Wilson 95% intervals.
2. `02_per_job_depth_comparison.png`: p=1 vs p=2 main-circuit success by **independent IBM job**, one line per job.
3. `03_expected_objective_gap.png`: monthly portfolio objective gap vs exact classical optimum.
4. `04_cash_allocation.png`: mean measured risky/cash decision; exact optimum cash reference when data are available.
5. `05_turnover.png`: mean traded ETF notional, not a claim of realized return.
6. `06_distribution_distance.png`: distance between measured and ideal output distributions.
7. `07_bitstring_distribution.png`: measured portfolio bitstrings in ETF ticker order, avoiding reversed Qiskit display order.
8. `08_isa_depth.png` and `09_two_qubit_gates.png`: native hardware resource audit, if corresponding S6 JSON manifests are available.

The script also writes `s6_s62_aggregate_metrics.csv`, `s6_s62_by_job.csv`, `s6_s62_paired_depth_results.json` and `S6_S6_2_analysis.md`, directly reusable as S7 inputs and figure sources.

## F. Interpretation and reporting rules

- **Primary outcome:** per-job main `P(exact optimum)` at p=1 versus p=2, paired within each job; report the individual trajectories and paired job-level differences.
- **Secondary outcomes:** main vs scrambled control, expected financial objective gap, mean cash weight, mean turnover and distance from ideal probability distribution.
- **Shot uncertainty:** binomial Wilson intervals capture finite sampling when shots are treated as Bernoulli outcomes; they do **not** establish robustness across hardware jobs.
- **Across-job uncertainty:** with >=3 completed jobs, the script reports an *exploratory* bootstrap interval by resampling **jobs** (not individual shots). With five jobs this remains statistically imprecise; do not claim a formal statistically conclusive effect on that basis alone.
- **Predefined comparison:** no cherry-picking of the highest-p(opt) job. Report all completed jobs, including zero-hit jobs. Explain exclusions or backend changes.
- **Noisy circuit causality:** deterioration at p=2 is consistent with higher error exposure (250 vs 116 2Q gates in the original job), but is not proof that additional gates alone caused it.
- **Control interpretation:** sign-scrambled Hamiltonians are different optimization objectives; this is a matched-resource *alternative-cost* control, not a true no-cost/noise-floor null.
- **Financial interpretation:** measured objective gap is not identical to an investment return deficit, and mean cash/turnover across the output distribution are not single tradable portfolios.
- **Capacity/cost:** keep IBM job IDs, session times, backend, estimated provider cost/quota usage if available, software versions and calibration records. Do not invent missing values.

## G. Exit criteria for S6.2

- [ ] Baseline plan created and source fingerprints verified.
- [ ] Four additional jobs completed, preferably over different time windows.
- [ ] Every job contains all four circuits with the same shot budget and frozen angles.
- [ ] Every job has a unique IBM job ID, raw count record and recorded execution date.
- [ ] QPU name, compilation/layout changes and calibration metadata documented.
- [ ] Graphs generated for baseline and **every** repeat without selectively removing outliers.
- [ ] Report paired per-job P(opt) depth difference, financial objective gap, cash and turnover outcomes.
- [ ] State all experimental limitations; then advance to **S7** and figures for QAIO.

If time or provider quota is insufficient, even 2–3 complete independent jobs can inform a **preliminary** conference result, but clearly indicate reduced repetition and statistical power. Do not claim the full S6.2 protocol was completed.
