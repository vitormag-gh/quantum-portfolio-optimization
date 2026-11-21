$D = ".\QPO_B2B3_Controlled_Submission"

python "$D\controlled_runner.py" plan
python "$D\controlled_runner.py" check-local
python "$D\controlled_runner.py" precheck --saved-account Vitor-free-ibm --available-ru 180
python "$D\controlled_runner.py" precheck --saved-account Vitor-free-ibm --available-ru 180
python "$D\controlled_runner.py" submit-one --saved-account Vitor-free-ibm --index 1 --available-ru 180 --authorize I_AUTHORIZE_ONE_IBM_JOB
python "$D\controlled_runner.py" reconcile --saved-account Vitor-free-ibm
python "$D\controlled_runner.py" plan
python "$D\controlled_runner.py" reconcile --saved-account Vitor-free-ibm

python run_remaining_campaign.py --check-only
python run_remaining_campaign.py --through-job 15 --wait-between-epochs

python QPO_B2B3_Preflight\verify_qiskit_locally.py
python QPO_B2B3_Preflight\live_backend_readonly.py --saved-account Vitor-free-ibm
Get-Content .\QPO_B2B3_Preflight\IBM_Live_Readonly_Preflight_Result.json -Raw



general compress command:

Compress-Archive `
  -Path .\results\S7_2 `
  -DestinationPath .\S7_2_complete_results.zip `
  -Force

7.3 - 
python scripts/run_s7_3.py --prepare
python scripts/run_s7_3.py --account-name Vitor-free-ibm --available-ru 6.0 --max-jobs 1 --confirm-hardware-run
python scripts/run_s7_3.py --account-name Vitor-free-ibm --available-ru 6.0 --max-jobs 3 --confirm-hardware-run

python scripts/plot_s7_3.py

python scripts/run_s7_3.py --account-name Vitor-free-ibm --available-ru 3.98 --max-jobs 1 --confirm-hardware-run

7.2 - 
python scripts/run_s7_2.py --dry-run
python scripts/run_s7_2.py --account-name Vitor-free-ibm --max-jobs 1 --confirm-hardware-run
python scripts/run_s7_2.py --account-name Vitor-free-ibm --max-jobs 4 --confirm-hardware-run
python scripts/run_s7_2.py --account-name Vitor-free-ibm --confirm-hardware-run
python scripts/plot_s7_2.py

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




Incorporate the financial diagnostics and classical benchmark results from Phase C.
Add the gate-calibration findings from B1, including the limitations of the fidelity approximation.
Include the optimizer-budget sensitivity analysis from Phase D.
Strengthen the discussion of computational limitations, reproducibility, and financial interpretation.