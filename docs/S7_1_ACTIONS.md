# S7.1 — Independent validation and robustness (QAIO 2027)

## Current outcome (28-job upload)

**Confirmed from original provider measurements**

- 28 unique IBM `ibm_marrakesh` jobs, 112 circuits, 114,688 measured shots.
- All 16,969 nonzero recorded bitstring/count rows exactly agree with provider `raw_counts_by_pub.json`.
- All 112 source-PUB orderings, shot totals, and reversed ETF ticker bitstrings reconcile.
- Independently recalculated all 112 exact-optimum hit counts, per-shot probabilities, Wilson finite-shot intervals, mean cash weights, and mean turnover metrics.
- 56 checks of recorded SHA-256 digests for provider counts and calibration snapshots passed.
- Original 28-job dataset remains unchanged. No extra QPU jobs submitted or charged by this audit.

**Important unresolved item:** The S6/S6.3 uploaded ZIP contains raw counts/manifests but **does not contain** `data/processed/U8_rolling_inputs.npz`, the original financial inputs. Consequently, mean objective gaps, independently recomputed exact objectives, and ideal-state distribution metrics cannot be independently verified from this ZIP alone. They are reported elsewhere but must remain marked **not independently audited** until the local check below passes. The script mathematically reconstructs S2, QUBO, Ising, optimum bits, ideal QAOA, and full 256-state energies directly from a *trusted* local S1 NPZ. It checks the locked S1 SHA-256, so a different data version will be refused.

## Run the final Phase A check in your original repository

Extract `S7_1_audit_update.zip` in the repository root (`C:\Users\riskf\OneDrive\quantum-portfolio-optimization`). These new files do not replace S6/S6.2/S6.3 outputs.

```powershell
python scripts/audit_s7_1.py --project-root .
```

This reads existing `results/S6/`, `results/S6_3/receipts/` and trusted local `data/processed/U8_rolling_inputs.npz`. It produces `results/S7_1/` with a Markdown audit, JSON integrity report, CSV tables and four graphical figures. It never imports IBM Runtime or submits quantum jobs. Do not use `--show`; this script always saves PNGs and exits.

If the results exist only inside a ZIP:

```powershell
python scripts/audit_s7_1.py --archive .\S6_S6_3_complete_results.zip --project-root .
```

Check that the console and `results/S7_1/S7_1_integrity_summary.json` say:

`"independent_financial_objective_and_ideal": "PASS"`

If the S1 file is missing, the audit safely finishes with `PENDING` for financial-model checks. If the financial input hash or objective calculations disagree, it raises a blocking error. Share the error; do not overwrite earlier artifacts.

## Verify Qiskit's measured-bit convention (local software test)

```powershell
python scripts/probe_qiskit_readout.py
```

This creates a known eight-qubit basis state with ticker bits `10100000` (SPY and VEA), compiles under a deliberately nontrivial physical layout, and reconstructs the classical measurement string. It should output `00000101` in Qiskit display order and `10100000` in ticker order. The probe uses a synthetic local backend, not an IBM connection. **It does not substitute for the stored historical ISA QASM**, which is unavailable in the archive.

## S7.1B — Supplemental later-day hardware protocol (optional; not yet executed)

Do not alter the preregistered 28-job primary set. Label any new runs `S7.1B robustness`, keep them in a separate output directory and preserve all successful and unsuccessful submissions.

Recommended additional data collection:

1. On **two or more different calibration dates**, run one paired job for each of the two entangling scenarios, `L3_T0.001` and `L10_T0.005`. This means **at least four additional IBM jobs**.
2. Freeze S1/S3 inputs, the S5 angles, `seed_transpiler`, backend, and an identical **initial logical-to-physical placement** for p=1 and p=2 in each comparison. Record initial and final layouts, gate count, depth, routing and a calibration snapshot. Both p=1/p=2 must be recompiled consistently under the locked placement; changing logical angles would create a different experiment.
3. Per depth, sample the original **main** circuit, the **scrambled-cost** control and a **gamma-zero** control (same mixer betas, all cost gamma set to zero). That is **six circuits per IBM job** (two depths × three arms), with 1,024 shots each or a preregistered common shot budget.
4. State explicitly: gamma-zero yields a theoretical uniform distribution, but may compile away ZZ gates. It is a **uniform readout / state-preparation null, NOT a same-depth entangling-noise control**. A true same-shape control requires an additional separately specified experimental design.
5. Select physical placement using current calibration properties and coupling graph; avoid assuming the original p=1 layout works optimally for all six circuits. A fixed initial placement still does **not** force identical post-routing gate exposure for different depths.
6. Use paired differences (main p1−p2) *within each job*, and separate grouping by calibration date. Report both unconditional and layout-stratified descriptive results; do not post hoc exclude poor outcomes.
7. Because there is no QPU connection in this environment, this update **does not submit** robustness jobs. Do not claim later-day or true fixed-ISA depth validation from the existing 28 jobs.

Estimated supplemental cost cannot be inferred confidently from the observed 0.05 RU per original four-circuit job: the proposed six-circuit jobs and routing may change costs. Preview the compiled circuits and IBM quota before submitting.

## S7.1C — Claims permitted in the paper

**Supported after provider-count audit:** p=1 has higher observed exact-optimum hit probability for both entangling scenarios across the same-day experiment, and the result changes in the zero-interaction control. Raw counts and cash/turnover measurements are consistent with Qiskit endianness and source conventions.

**Conditioned on final S1 PASS:** expected objective gaps and exact-optimum bitstrings have been independently verified using the locked financial data; ideal QAOA and experimental distribution distances can then be certified.

**Not supported:** causal identification that *two-qubit noise alone* caused the depth reversal; long-term drift robustness; uniform-noise-floor performance from scrambled-cost controls; realized investment returns; or quantum advantage over exact enumeration and simulated annealing.
