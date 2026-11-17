# S7.2 supplementary experiment protocol (v1.0)

**Date:** November 2026. **Status:** proposed/implemented, no new IBM jobs executed by the package author.

## Primary research questions

1. Holding risk aversion at lambda=3, does removing the transaction-cost coefficient tau=0.001 change ideal-vs-hardware exact-optimum probability, objective gap or QAOA depth response?
2. Holding tau=0.001, does changing lambda from 3 to 10 change depth response and financial decision quality?
3. Holding tau=0.001, does removing the covariance term (lambda=0) eliminate native two-qubit interactions and the apparent depth-related degradation?
4. Is p3/p4 useful under ideal simulation yet impaired by additional physical circuit depth and native two-qubit gates?

All four comparisons use a new, same-configuration L3_T0.001 reference. U8 is 8 ETFs with cash residual, as validated in S1–S4.

## Factor structure

This is not a full lambda × tau factorial. It is a series of controlled one-factor changes relative to the same reference. Each scenario is separately trained with an identical COBYLA budget, then evaluated using the same shots, pinned initial physical mapping, p range and available device. This makes the *pipeline* comparison fairer but not a pure intervention on a compiled circuit because fitted parameters differ.

## Hardware design

- IBM `ibm_marrakesh` (current operational state must be checked at runtime); fixed initial physical qubits q0..q7 = [7,6,8,5,17,4,3,2] recorded from the 2026-11-12 S6 baseline.
- 4 scenarios × 4 independent QPU jobs per scenario = 16 jobs.
- Each job consists of 9 SamplerV2 PUBs: (main,scrambled) × p1,p2,p3,p4 plus p1 uniform-readout reference.
- Frozen per-scenario, per-depth ideal COBYLA angles. 4096 hardware shots/PUB, 36,864 shots/job; 589,824 shots total. Optional 8192 **before locking** at higher resource cost.
- Intentional interleaved schedule to partially balance scenario/order. For cross-calibration repeatability use separate QPU sessions on later days, not just new job IDs.
- Cost rationale: more measurement shots reduce sampling error; p3 and p4 add nontrivial Ising mixer/cost layers and real native operations. No idle gates/artificial waits are added.
- Raw counts, run manifest, actual RU if available, backend properties, and full compiled ISA QPY saved before any statistical interpretation. No token material stored.

## Analysis

Primary: measured P(opt), within-job p1-p2 and p2-p4 difference. Secondary: expected objective gap, measured cash and turnover, ideal P(opt) and total-variation distance, role of controls and native gate counts.

Per-shot Wilson intervals quantify shot noise; paired job variation quantifies across-job variation only. The 4 jobs/setting are exploratory especially if all under one calibration. Do not equate independent jobs with independent device calibration periods.

Report baseline classical exact optimum and SA separately, explicitly noting all 256 U8 states can be enumerated.

## Control caveats

- Original vs scrambled-cost: scrambled sign Ising interaction locations are preserved, but gate compilation/layout may differ; NOT a uniform noise baseline.
- Zero-cost uniform reference: ideal prob of any unique optimum is 1/256. It is short, with interactions mostly compiled away; does NOT isolate error on an entangled QAOA circuit.
- Lambda=0, tau>0 changes only linear terms, which can also compile into short product-state circuits at p1..p4. Treat as structural control rather than fair depth/2q-gate comparison.
- The pinned initial layout eliminates one known p1/p2 difference in initial placement, but routing and device properties can still vary. The QPY artifacts enable actual ISA readout verification.

## Stop/accept rules

- Source S1/S3/S4/S5 fingerprints must match; train S5 locally once and lock provenance.
- Explicit user authorization flag before any real IBM submission.
- Do not resubmit a job after an unknown/failed receipt until the IBM job ID/status is reconciled.
- Minimum real hardware pilot with actual RU measurement before submitting larger batch.
- Reject mismatched fixed initial layout and empty or inconsistent PUB results.
- Default projected S7.2 cap: 5.5 RU (not a substitute for provider quota limits).
- Grouped analyses use only completed, audited new S7.2 jobs and keep the 28-job primary dataset unchanged.
