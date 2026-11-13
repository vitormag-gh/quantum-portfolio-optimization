# S6.3 — Multi-Scenario IBM Quantum Hardware Benchmarking

**Research track:** QAIO 2027, *Benchmarking QAOA for Cash-Aware Portfolio Rebalancing on Real Quantum Hardware*  
**Version:** 1.0 — November 12, 2026  
**Scope:** U8, financial snapshot 2025-12-31, fixed 12.5% ETF blocks + residual cash.

## 1. Why S6.3?

S6/S6.2 produced five completed IBM `ibm_marrakesh` jobs for L3_T0.001, each with paired QAOA p=1 and p=2 circuits and corresponding scrambled-cost controls. In those five jobs, p=1 achieved a higher measured exact-optimum probability than p=2, although noiseless simulation favoured p=2. Those five executions were all close together in time. S6.3 tests both temporal repeatability and generalization across financial objective structure.

The S6.3 plan **reuses those five jobs without rerunning them** and adds **23 separate IBM jobs**:

| Scenario | Existing jobs | New S6.3 jobs | Total | Reason |
|---|---:|---:|---:|---|
| `L3_T0.001` | 5 | 7 | **12** | Time repeatability of the main depth reversal |
| `L10_T0.005` | 0 | 8 | **8** | High risk-aversion and transaction-cost scenario |
| `L0_T0` | 0 | 8 | **8** | Zero ZZ covariance-interaction limit |
| **Total** | **5** | **23** | **28** | Multi-scenario device study |

### Fixed settings

- Backend: **same IBM device as S6.2**, automatically read from your locked plan (`ibm_marrakesh` in your existing records).
- 8 qubits, depths **p=1 and p=2**, **1,024 shots per circuit**.
- One IBM job per repetition; each contains **four circuits**: p=1 main, p=1 scrambled-cost control, p=2 main, p=2 scrambled-cost control.
- Same S1/S3/S4 financial history and previous portfolio, same saved S5 angles; **no on-hardware parameter retraining**.
- Same control seed, transpilation seed, and optimization level as S6/S6.2.
- Post-transpilation circuit layout/2Q counts can still differ even with a fixed seed. **Inspect recorded S6 JSON and hardware calibration snapshots** before interpreting noise or causal explanations.
- Fixed, interleaved queue: L3, L10, L0, L3, L10, L0 … until targets are filled. This reduces complete confounding of scenarios with one time period.

## 2. Installation — copy new files only

Extract `qaoa-portfolio-lab_S6_3_update.zip` into the **existing** `C:\Users\riskf\OneDrive\quantum-portfolio-optimization\` project, preserving its folder structure.

```text
quantum-portfolio-optimization/
├── scripts/
│   ├── run_s6.py                      # EXISTING, unchanged
│   ├── run_s6_2.py                    # EXISTING, unchanged
│   ├── plot_s6_results.py             # EXISTING, unchanged
│   ├── run_s6_3.py                    # NEW: batch execution
│   └── plot_s6_3_results.py           # NEW: charts/analysis
├── docs/
│   └── S6_3_multiscenario_hardware.md # NEW: this document
├── results/
│   ├── S6/                           # EXISTING jobs + new job manifests/CSVs
│   ├── S6_2/                         # EXISTING plan and receipts; never altered
│   └── S6_3/                         # NEW plan, receipts, figures, analyses
└── data/, src/, notebooks/           # EXISTING, unchanged
```

**Do not replace or rename** your S6, S6.2, financial data or S5 angle files. S6.3 requires all four completed `s62_replicate_XX.json` receipts, their corresponding source S6 JSON manifests and both CSV output files from each job.

Install plotting requirements (if not already installed):

```powershell
pip install -r requirements-s6-analysis.txt
```

## 3. Single-command execution: all 23 jobs

First, preview and verify the pre-existing experiment history. This does not contact IBM or consume quota:

```powershell
python scripts/run_s6_3.py --dry-run
```

**One command for ALL 23 additional real IBM jobs:**

```powershell
python scripts/run_s6_3.py --account-name Vitor-free-ibm --confirm-hardware-run
```

The script loops **sequentially**, waits for each job to finish, saves its manifest/CSV/receipt, and then submits the next. It never runs 23 jobs in parallel. After the batch it automatically generates all charts and summary CSVs, if the plotting script and dependencies are installed. The explicit `--confirm-hardware-run` flag is always required to submit to IBM.

**Scientific caution:** Without inter-job spacing, 23 back-to-back jobs mainly measure *short-term* repeatability; that would not prove consistency across different calibration days. For an unattended spaced batch, add e.g. `--min-gap-minutes 120` (at least two hours between jobs). The terminal and computer must remain active throughout; closing the process stops future submissions, but the already submitted job may still be running on IBM and must be inspected before retrying. For evidence across days, the more controllable approach is to submit **2–3 jobs per day** with the commands below.

## 4. Smaller batches / selected scenarios / single slots

**Only three additional jobs now** (same command tomorrow resumes from the next pending slot):

```powershell
python scripts/run_s6_3.py --account-name Vitor-free-ibm --confirm-hardware-run --max-jobs 3
```

**Only two jobs from the difficult financial scenario:**

```powershell
python scripts/run_s6_3.py --account-name Vitor-free-ibm --confirm-hardware-run --only L10_T0.005 --max-jobs 2
```

**All pending zero-variance-interaction jobs:**

```powershell
python scripts/run_s6_3.py --account-name Vitor-free-ibm --confirm-hardware-run --only L0_T0
```

**Exactly one specific job:**

```powershell
python scripts/run_s6_3.py --account-name Vitor-free-ibm --confirm-hardware-run --slot L3_T0.001:03
```

**Status at any time, no IBM connection:**

```powershell
python scripts/run_s6_3.py --status
```

**Preview exactly the next three jobs (safe):**

```powershell
python scripts/run_s6_3.py --dry-run --max-jobs 3
```

`--max-jobs` means **maximum NEW submissions in this invocation**, not a new total target. Completed job slots are always skipped. Reissuing the same all-jobs command after a clean stop resumes from the next pending slot. The experiment plan remains locked for comparability.

## 5. RU budget and guardrails

Your estimate: **0.05 RU per IBM job**; balance reported: **9.9 RU**. For 23 new jobs, estimated incremental use is **1.15 RU**, leaving around **8.75 RU** if that estimate holds, ignoring any changes since your last quota check. If you have already consumed additional RUs, adjust accordingly. These are **estimates, not IBM-platform price checks or enforced caps**.

The runner internally caps **estimated S6.3 cumulative usage at 1.5 RU**, unless overridden with `--max-estimated-ru`. It does not know the actual provider charge or resource balance and therefore cannot prevent a provider-side overrun if actual consumption differs. Review usage in IBM after the initial batch. S6.3 does **not** replay the five earlier jobs.

Safety and repeatability:

- No API tokens in code, receipts or logs; reuse `Vitor-free-ibm` saved local account.
- No provider connection on `--status` or `--dry-run`.
- Before each submission, validates financial input / S5 angle fingerprints against S6.2.
- Creates a **write-ahead per-slot receipt** before starting the underlying S6 runner.
- Distinct IBM job IDs; checks original four-circuit case set, backend, shots, protocol and saved CSVs.
- An interrupted or failed attempt remains **blocked**. It is deliberately **never retried automatically**, because the provider might have received a chargeable job even if the local script failed.
- A verified completed S6 manifest can be recovered after a local crash without resubmitting to IBM.
- A lock file prevents concurrent S6.3 batch processes. If the process unexpectedly crashes, first establish it is no longer running and inspect any blocked receipt/provider job before removing a stale lock.
- To halt between jobs press `Ctrl+C`, preferably during a configured inter-job pause. Stopping while a job is in progress requires manual inspection of its IBM job status before doing anything else.

The original S6.2 plan and receipts are not updated or overwritten.

## 6. Graphs — new multi-scenario analysis

After a batch finishes the runner automatically runs the local analysis once. In a separate terminal, you can also use:

```powershell
python scripts/plot_s6_3_results.py --show
```

This opens the cross-scenario overview charts (individual detailed scenario graphs are saved as PNG files). To regenerate all figures and analysis files without opening windows:

```powershell
python scripts/plot_s6_3_results.py --no-show
```

For periodic updates as new jobs complete (this is local file monitoring, not IBM job polling):

```powershell
python scripts/plot_s6_3_results.py --watch --refresh 30
```

Output folder:

```text
results/S6_3/
├── U8_s63_plan.json                   # fixed experiment plan
├── receipts/                          # one write-ahead JSON per new job
├── analysis/
│   ├── s63_all_scenario_aggregate.csv
│   ├── s63_all_job_metrics.csv
│   ├── s63_paired_depth_summary.csv
│   └── S6_3_analysis.md
└── figures/
    ├── 00_cross_scenario/             # ideal vs hardware; paired effects; gaps; cash; TVD; gates
    ├── L3_T0.001/                      # 9 figures from all existing + new jobs
    ├── L10_T0.005/                     # 9 scenario-specific figures as jobs finish
    └── L0_T0/                          # 9 scenario-specific figures as jobs finish
```

The same checks used in S6.2 are applied to the actual per-bitstring raw counts, optimal-hit statistics, cash and turnover decisions, objective gaps and distance from ideal. Outputs are computed from results, not hard-coded probabilities.

## 7. Publication analysis and limitations

**Primary outcome:** paired within-job P(exact optimum) for QAOA p=1 vs p=2, by scenario. Report *each job*, not only the highest hit rate, and the distribution of within-job differences. Compare S5 ideal P(opt) against all hardware results.

**Secondary outcomes:** expected portfolio objective gap, average risky/cash selection, average turnover, total-variation distance, main-vs-scrambled controls, transpiled 2Q gates / ISA depth and backend calibration data where available.

**Inference:** Each job groups its own shots; binomial intervals on aggregated shots describe shot noise, not between-job calibration variability. Use paired job-level differences for reproducibility. Bootstrap intervals over 8–12 jobs remain exploratory if runs share calibration periods. A reversal in one scenario is not by itself generalization, and dependence on 2Q-gate count is **correlational rather than causal**. Classical exact enumeration over 256 bitstrings and simulated annealing remain efficient; **do not claim quantum computational advantage**.

**Important distinction:** L0_T0 is a simplified financial Hamiltonian without covariance ZZ terms; it is not a hardware noise calibration/control. Scrambled-cost controls are cost-altered alternative circuits, **not** uniform-random controls.

Finally, use IBM job timestamps, calibration snapshots and physical layouts for the paper's reproducibility appendix. The 23 new jobs can be submitted through **one command**, but distributing them across distinct days improves the scientific credibility of the hardware-variability analysis.
