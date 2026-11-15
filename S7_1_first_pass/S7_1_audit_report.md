# S7.1 — Independent audit of S6/S6.2/S6.3 hardware measurements

**Integrity:** 28 unique IBM jobs, 112 circuits, 114,688 raw shots. Raw provider counts are byte-equivalent in content to CSV counts by PUB. SHA-256 matches passed: 56.
**Qiskit bit ordering:** all observed keys and `ticker_order_bits` columns satisfy `ticker_order_bits == qiskit_bitstring[::-1]`; the saved Qiskit source constructs `measure_all()` before transpilation. This is a consistency audit, not direct inspection of missing historical ISA circuit text.
**Financial objective verification:** **PENDING:** S1 trusted financial NPZ absent from supplied archive. Recorded objective means, ideal curves, TVD and best-observed financial portfolios have not been independently recalculated in this pass. Run this script inside the original project root, which has S1. Do not claim this check passed yet.
**Statistical caveat:** per-circuit and pooled Wilson CIs quantify finite-shot uncertainty only. Job-level paired bootstrap is exploratory; same-day executions are not independent calibration observations.
**Controls:** scrambled-cost control is not a uniform distribution. Uniform 1/256 is a *theoretical reference* for one optimum, not measured on IBM. Gamma=0 can compile away two-qubit gates and is not automatically same-shape.
**Financial claim:** expected objective gaps are monthly model units, not realized return in basis points. Most frequent, best observed, expected allocation and per-shot exact hit probability differ.
**Classical baseline:** 256 states allow trivial exact enumeration; prior S4 SA success must be reported. No quantum advantage.
**Time window:** 2.98 hours between first and last submission (not distinct calibration days).
**Calibration last-update values in archived property snapshots:** ['2026-11-11 05:07:21-05:00', '2026-11-12 18:15:35-05:00', '2026-11-12 18:53:48-05:00']

## Main paired depth results
| Scenario | Jobs | Mean p1−p2 (pp) | Exploratory 95% job bootstrap (pp) | p1-win jobs |
|---|---:|---:|---:|---:|
| L0_T0 | 8 | -0.50 | -1.37 to +0.27 | 3/8 |
| L10_T0.005 | 8 | +2.47 | +1.88 to +3.00 | 8/8 |
| L3_T0.001 | 12 | +6.31 | +5.04 to +7.58 | 12/12 |

## Comparison of exact optimum detection to alternative metrics
1. **Per-shot P(opt)**: relative frequency of measured exact state (primary experiment endpoint).
2. **Best-of-1,024**: at least one exact optimum in each 1,024-shot sample; usually 1 even if per-shot quality is poor.
3. **Modal sample**: most frequently measured portfolio, generally not the optimal portfolio.
4. **Expected objective**: expectation of monthly risk-return-turnover penalty; requires S1 source for independent verification.
5. **Mean cash and turnover**: averages of decisions across measured distributions, not a single implemented portfolio.

## Required remaining check before locking S7
Run `python scripts/audit_s7_1.py --project-root .` inside the actual project with `data/processed/U8_rolling_inputs.npz` present, then confirm independent financial audit PASS.
Optionally run `python scripts/probe_qiskit_readout.py` locally to verify nontrivial layout/readout bit order with the installed Qiskit SDK (does not connect to IBM).
Do not delete or exclude layout-changing jobs. Stratify or add layout as a covariate only with complete disclosure.
Additional later-day calibration jobs should be labelled robustness-only and kept separate from the original 28 jobs.
