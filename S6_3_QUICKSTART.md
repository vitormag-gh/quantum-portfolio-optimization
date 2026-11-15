7.1 - results
python scripts/probe_qiskit_readout.py
python scripts/audit_s7_1.py --project-root 


# Quantum Portfolio Optimization — S6.3 Quick Start

Extract the ZIP **into your existing project root** (not into a new project). Your completed S6/S6.2 runs and all financial data remain untouched.

**Preview, no IBM access:**

```powershell
python scripts/run_s6_3.py --dry-run
```

**Run all 23 new IBM jobs with one command (real QPU usage):**

```powershell
python scripts/run_s6_3.py --account-name Vitor-free-ibm --confirm-hardware-run
```

**Recommended for independent calibration periods: run three per day, then use exactly the same command next time:**

```powershell
python scripts/run_s6_3.py --account-name Vitor-free-ibm --confirm-hardware-run --max-jobs 3
```

**Monitor locally:**

```powershell
python scripts/run_s6_3.py --status
```

**Show cross-scenario charts in another terminal:**

```powershell
python scripts/plot_s6_3_results.py --show
```

**Automatically export charts:** The runner exports charts after a batch finishes. You can also run `python scripts/plot_s6_3_results.py --no-show` at any time.

**Budget:** Five jobs already completed; 23 new planned. At an **estimated** 0.05 RU/job, the 23 new jobs use ~1.15 RU; actual provider consumption is variable. Script's local estimated budget guard is 1.50 RU. The 5 old jobs are not resubmitted.

**Scientific note:** An all-at-once run will not establish cross-day drift. To spread one unattended batch across time, add `--min-gap-minutes 120` (long-lived PowerShell session required); better still, submit separate 2–3-job batches on different days.

Full methodology and safety/restart instructions: `docs/S6_3_multiscenario_hardware.md`.


Compress-Archive `
  -Path .\results\S6_3, .\results\S6 `
  -DestinationPath .\S6_S6_3_complete_results.zip `
  -Force