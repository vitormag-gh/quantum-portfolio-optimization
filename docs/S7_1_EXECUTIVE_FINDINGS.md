# S7.1 — Audit findings and manuscript-ready interpretation

**Study:** 28 IBM `ibm_marrakesh` jobs, 3 financial scenarios, 4 circuits/job, 1,024 shots per circuit, 114,688 shots. **Audit date:** November 2026. **Status:** Provider counts/statistics verified; independent S1 financial and compiled ISA readout verification remain pending on the user's machine.

## Audit outcomes

| Original recommendation | Result | Next action |
|---|---|---|
| #1 Uniform / gamma-zero control | **Not executed.** The figure's 1/256 line is a theoretical reference, not IBM measurement | Optional separate supplemental experiment; gamma-zero is not a same-shape entangling control |
| #2 Later-day fixed-initial-layout repeats | **Not executed.** Original data spans ~2.98 hours | Optional later-day S7.1B only; keep separate from 28-job main study |
| #3 Bit order and mapping | **PASS** for source convention, source-PUB-to-CSV, 16,969 record conversions and 112 observed P(opt)/cash/turnover recalculations. **Pending** historical ISA-QASM circuit-level proof | Run local nonidentity-layout Qiskit probe and independent S1 audit |
| #4 Statistical intervals and paired differences | **PASS**; full job-level and pooled finite-shot summaries written to CSV | Distinguish bootstrap from time/calibration uncertainty in manuscript |
| #5 Separate endpoints | **PASS**; per-shot hit, modal portfolio, best-of-1,024, expected cash/turnover separated | Do not equate best-of-1,024 success with strong sampling performance |
| #6 Classical enumeration and simulated annealing | 256-state exact baseline noted; S4 benchmark previously reported SA 360/360 successes, but S4 raw outputs are **not in supplied ZIP** | Cite existing S4 artifacts; do not claim reaudited here |
| #7 Units of financial gap | Described correctly as monthly objective units; independent numerical S2 recalculation is **PENDING** without S1 NPZ | Run local independent S1 check |
| #8 Layout sensitivity | **PASS for descriptive audit**; every entangling p1/p2 pair uses different logical-to-physical placements | Report explicitly; no causal gate-noise attribution or selective exclusions |

## Verified measurements

| Scenario | Jobs | P(opt) p=1 | P(opt) p=2 | p1−p2 | Exploratory job-bootstrap 95% | p1 greater in jobs |
|---|---:|---:|---:|---:|---|---:|
| `L3_T0.001` | 12 | 16.81% | 10.50% | +6.31 pp | +5.04 to +7.58 pp | 12/12 |
| `L10_T0.005` | 8 | 4.88% | 2.42% | +2.47 pp | +1.88 to +3.00 pp | 8/8 |
| `L0_T0` | 8 | 19.36% | 19.86% | −0.50 pp | −1.37 to +0.27 pp | 3/8 |

The intervals above resample **jobs**, not calibration days. The short experiment span and shared device operating conditions make generalization across calibration periods untested. Pooled per-shot Wilson intervals are available separately in `S7_1_aggregate_metrics.csv`.

## Stronger financial interpretation from the endpoint decomposition

**All 28 main p=1 jobs and all 28 main p=2 jobs contained at least one exact-optimum bitstring within 1,024 shots.** Therefore, the binary "did the job ever find the optimum?" metric is uninformative for distinguishing these circuits. The meaningful outcome is **how often** the optimum was sampled, and what the distribution implies for the expected objective, cash and turnover. Separately, the optimum was the **modal state in all twelve L3 jobs at each depth, none of the eight L10 jobs at either depth, and all eight L0 jobs at each depth**. Report these alongside per-shot success rates; do not conflate them.

For the known optimum index 5 in the first L3 experiment, the Qiskit printed string is `00000101` and the ETF ticker-order string is `10100000`, selecting SPY and VEA (12.5% each) with 75% in cash. The raw count CSV and provider JSON reflect this convention consistently. The available historical manifest records Qiskit `measure_all()` being used; a formal compiled-ISA measurement-wire audit is impossible from only the QASM hashes and should not be claimed.

## Physical device finding

In L3 and L10, zero of the 20 paired jobs share the same p=1/p=2 logical-to-physical **initial** placement, even when gate counts/depths are identical across different jobs. In L0, all eight p1/p2 pairs share the same placement but have zero two-qubit gates and transpiled depth six for both nominal depths. The data therefore support a **compilation-and-depth-associated** practical performance difference, not a clean causal isolation of quantum noise.

Three unique IBM calibration snapshots appear in the archive. Their `last_update_date` entries are November 11 at 05:07, November 12 at 18:15, and November 12 at 18:53 (recorded UTC-5 for each source snapshot). All primary experiment submissions nevertheless span approximately three hours on November 12 local time.

## Manuscript-ready cautious result paragraph

> In 28 IBM Marrakesh jobs spanning three cash-aware ETF optimization scenarios, the measured probability of obtaining the exact classical optimum was higher for QAOA depth p=1 than p=2 in all 12 paired jobs for the moderate-risk scenario (16.81% versus 10.50%, +6.31 percentage points) and all eight paired jobs for the high-risk/high-cost scenario (4.88% versus 2.42%, +2.47 percentage points). A third scenario with no compiled two-qubit gates exhibited no consistent depth advantage (19.36% versus 19.86%). The deeper entangling circuits contained 250 native two-qubit gates compared with 116 for p=1. Because the optimizer was recompiled with different physical-qubit placements across depth conditions, and all measurements were collected within approximately three hours, these results should be interpreted as hardware-and-compilation-associated depth sensitivity rather than causal evidence that two-qubit gate noise alone produced the reversal. The best-of-1,024 success criterion was saturated in every main job and should not substitute for sampling probabilities and objective-distribution metrics.

**Important:** Do not insert "independently verified objective gaps" until `audit_s7_1.py` has been run with the locked S1 financial NPZ in the local project and reports `independent_financial_objective_and_ideal = PASS`.
