# S7.3 Supplementary experiment: controlled two-qubit noise amplification

**Research question.** Are the poor p=4 hardware outcomes in the L3_T0.001 portfolio scenario consistent with accumulation of two-qubit gate errors, rather than solely differences between ideal optimized parameters or variations in the financial objective?

**Reference.** Previously executed eight-qubit U8 scenario L3_T0.001, decision date 2025-12-31, on `ibm_marrakesh`. Reuse saved, validated QPY of the first S7.2 job, p=1 and p=4, without retraining QAOA angles.

**Intervention.** Post-compilation local folding of all native 2-qubit self-inverse gates: one gate `G` is replaced by `G(G†G)^k` for k=0,1,2. Nominal factor is 2k+1. This leaves the mathematical circuit unitary unchanged. Hardware may still realize different noise under the extra pulses.

**Design.** Three independent QPU submissions. Each carries twelve repetitions of six variants, randomly interleaved (separate random ordering seed per job), at 4096 shots/circuit. 216 published circuits total, 884,736 shots, before any unplanned failures. Use immutable circuits across jobs and record backend/calibration snapshots and QPU resource units when available.

**Primary endpoint.** Exact optimum probability P(opt), with S4 exact portfolio bitstring `10100000` in ticker order; raw provider bitstrings are reversed. Compare within-depth across folding factors 1/3/5. Report measurement uncertainty from per-shot Wilson 95% intervals, and separate between-job variation. Use the uniform theoretical 1/256 as a **reference**, not as a measured noise-free control.

**Secondary endpoints.** Native two-qubit gate count, compiled depth, relative P(opt) loss, fraction of observed distributions approaching the uniform reference. Analyze each QAOA depth separately first; p=1 versus p=4 comparisons remain potentially confounded by separate starting physical layouts.

**Validity checks.** Base QPY SHA256; native gate alphabet; 2q gate multiplication; preserved measurement instruction sequence and classical registers; 4096 shots per published circuit; output/receipt hashes and nonduplication. No further transpilation after folding. For future formal publication, consider retrieving measurement-calibration records and raw provider job metadata separately.

**Interpretation.** Monotonic P(opt) deterioration with increased folding is consistent with gate-error accumulation. It cannot isolate all hardware effects (pulse calibration, coherent errors, measurement drift, routing and scheduling effects). 5× folding of p=4 (nominally 2605 entangling gates) may suppress the signal toward uniform or the actual device noise floor. Negative/noise-floor results remain scientifically useful.

**Workload.** IBM public quick formula gives ~1.75 RU/job and 5.26 RU overall from 884,736 executions. This is a **minimum-style heuristic**, not a reliable upper bound for deep circuits; official service estimates include real instruction durations and overhead. Stage hardware submission behind a pilot and enforce conservative operational checks. User must inspect current available RUs and approve each submission via `--confirm-hardware-run`.

**Pre-registration and disclosure.** This is a clearly labelled *supplementary post-hoc robustness study*, designed after reading S7.2, and kept separate from original 28-job S6/S6.3 results and 16-job S7.2 results. No quantum advantage is claimed.

**Literature / methodology:** IBM Quantum Documentation, *Zero-noise extrapolation with gate folding and custom extrapolation*; *Workload usage*; *Choose the right execution mode*.
