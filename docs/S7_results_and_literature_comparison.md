# S7 research note — IBM QAOA portfolio benchmarking and comparison with prior work

**Working paper:** *Benchmarking QAOA for Cash-Aware Portfolio Rebalancing on Real Quantum Hardware*  
**Study snapshot:** U8, decision date 2025-12-31  
**Device:** IBM `ibm_marrakesh`  
**Evidence:** 28 IBM jobs, 4 circuits/job, 1,024 shots/circuit, 114,688 total measurements.  
**Status:** exploratory hardware benchmark, no quantum-advantage claim.

## Executive results

There are 12 paired jobs for `L3_T0.001`, 8 for `L10_T0.005`, and 8 for `L0_T0`. For each, classical noiseless p=1 and p=2 QAOA angles were frozen before hardware execution. Each job includes p=1 and p=2 main circuits and matched scrambled-cost controls. All circuits' counts reconcile to 1,024 shots per job/circuit. The two entangling scenarios show lower hardware probability of the exact optimum at p=2, despite higher noiseless p=2 probability. The no-entangling scenario shows no consistent depth penalty; both compiled p settings have depth 6 and zero two-qubit gates.

| Scenario | Jobs | Ideal p1 | Ideal p2 | IBM p1 | IBM p2 | paired p1−p2 | Exploratory job bootstrap 95% | compiled 2q gates p1/p2 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| L3_T0.001 | 12 | 37.20% | 40.52% | 16.81% | 10.50% | +6.31 pp | +5.01 to +7.58 pp | 116 / 250 |
| L10_T0.005 | 8 | 7.06% | 9.03% | 4.88% | 2.42% | +2.47 pp | +1.87 to +3.00 pp | 116 / 250 |
| L0_T0 | 8 | 23.35% | 23.67% | 19.36% | 19.86% | −0.50 pp | −1.38 to +0.27 pp | 0 / 0 |

The bootstrap intervals are based on jobs, but **jobs were clustered within a short period on one calendar day**. They do not identify between-day calibration uncertainty; overlapping physical qubit maps/compiled circuits also complicate causal interpretation. Differences between scenarios cannot be attributed entirely to noise because Hamiltonians, angles, landscapes and optimum distribution also differ.

### Financial performance

| Scenario | Expected monthly objective gap, p1 | p2 | Cash mean p1 | p2 | Mean traded fraction p1 | p2 | Total variation distance p1 | p2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L3_T0.001 | 0.000822 | 0.001050 | 65.86% | 63.36% | 37.96% | 39.75% | 0.369 | 0.544 |
| L10_T0.005 | 0.001879 | 0.002335 | 71.75% | 67.37% | 37.53% | 38.71% | 0.338 | 0.509 |
| L0_T0 | 0.000528 | 0.000515 | 44.40% | 44.27% | 50.91% | 51.42% | 0.137 | 0.127 |

These metrics are means over *all observed portfolio states*, not backtest return shortfalls. The objective aggregates excess return, portfolio risk and transaction cost in monthly model units. The cash fractions are ensemble-average allocations, not a proposed tradable portfolio. All 256 candidate bitstrings are feasible for this cash-aware selection formulation.

### Interpretation

- Both nonzero-risk scenarios retain a nontrivial optimization signal and find the exact optimal bitstring more often with p=1; all 12 L3 jobs and all 8 L10 jobs favour p=1.
- Relative retention of ideal P(opt) in L3: p=1 **45.2%**, p=2 **25.9%**. For L10: p=1 **69.2%**, p=2 **26.8%**. For L0 (zero entangling gates): p=1 **82.9%**, p=2 **83.9%**.
- The entangling circuits double compiled depth (217 versus 434) and increase two-qubit gates (116 versus 250); the non-entangling comparison compiles to equal depth 6 and 0 two-qubit gates. This is consistent with the hypothesis that added physical gates amplify practical losses, but is **not a controlled causal identification** of two-qubit noise.
- Scrambled-cost controls are *not uniform controls*. Their distributions depend on a different objective and optimized parameters; they are a useful structural comparator, not a quantitative depolarizing noise-floor estimate. A gamma=0 uniform null would be a stronger additional control.
- No quantum advantage: the eight-bit space is trivially enumerated exactly, and earlier simulated annealing experiments recovered the exact optimum reliably.

## Closest related research — what is genuinely comparable?

### Faryad (2026), *Batched pattern search for QAOA parameter optimization on cloud-accessed quantum hardware*, arXiv:2609.13669

- **Device and portfolio:** real IBM `ibm_fez`; portfolio selection for 6, 8, 10 and 12 equities; hard **B=n/2** cardinality constraint, whereas ours allows cash and does not enforce fixed number of assets.
- **Relevant quantitative result:** for n=8, p=1 to p=5, measured *conditional approximation ratios* **0.659, 0.781, 0.784, 0.772, 0.747**; corresponding ideal ratios **0.692, 0.885, 0.932, 0.959, 0.968**. Measured ratio peaked at p=2–3, despite continued ideal improvement. 8,192 shots per depth point.
- **Important difference:** their p=2 outperforms p=1; ours shows the reverse in the entangling instances. This is not a failure to reproduce because their objective, constraints, measured metric, physical device, transpilation/layout, mitigation settings, optimization and number of 2q gates differ.
- **Useful methodological precedent:** calculate exact portfolios, cross-check Ising energies, record native gate counts/physical layouts, release bitstrings, use same-depth gamma=0 noise-floor control and drift repeat.
- Source: https://arxiv.org/html/2609.13669 (Sections VI and VII.5, Table 6).

### Brandhofer et al. (2023), *Benchmarking the performance of portfolio optimization with QAOA*, Quantum Information Processing 22:25

- Constrained equity portfolio selection, real DAX data, ideal/shot-noisy/depolarizing simulations, multiple mixers and depths.
- Shows that expected QAOA quality and probability of optimum depend on mixer, initialization, instance difficulty, noise and circuit depth; more layers or more entangling operations are not unconditionally better under noise.
- Does **not** provide a directly matched 28-job comparison of p=1 and p=2 on IBM Marrakesh for a cash-aware ETF model.
- Source: https://doi.org/10.1007/s11128-022-03766-5 (Sections 4.1–4.3).

### Baker & Radha (2022, updated preprint), *Wasserstein Solution Quality and the QAOA: A Portfolio Optimization Case Study*, arXiv:2202.06782

- Measured QAOA on multiple quantum hardware platforms for small portfolios (2–5 qubits), varying depth and examining distributions.
- Reported optimal depth p=5 for most tested n=2 systems, and p=4 for n=3 on a trapped-ion QPU. Found variation in measured solution quality beyond finite-shot variation, motivating repeated hardware tests.
- Similar question, but different device/problem sizes and Wasserstein metric.
- Source: https://arxiv.org/abs/2202.06782.

### Shen, Hao & Lee (2026), *Benchmarking Quantum Solvers in Noisy Digital Simulations for Financial Portfolio Optimization*, Entropy 28(8):916

- Compared QAOA and QITE using Markowitz Hamiltonians. **QAOA was simulated under controlled noise; hardware runs were for offline-compiled QITE**, not a complete QAOA hardware optimizer. As two-qubit noise increased, simulated QAOA errors increased.
- This is evidence about noise sensitivity and a relevant methodological benchmark, **not another published real-IBM QAOA depth comparison**.
- Source: https://doi.org/10.3390/e28080916.

### Addagada (2026 preprint), *Constrained Portfolio Optimization on Gate-Based Quantum Hardware*, SSRN 7317798

- Runs 10-asset portfolio QUBO on **IBM `ibm_marrakesh`**, using *depth-1 warm-started QAOA* with 4,096-shot sampling and comparing other solvers; exact optimum recovered in its reported example.
- Same hardware device family and financial optimization domain, but not a matched p=1 versus p=2 depth study, and the article is a **preprint** rather than established peer-reviewed evidence.
- Source: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7317798.

### Hodson et al. (2019), *Portfolio Rebalancing Experiments Using the Quantum Alternating Operator Ansatz*

- Eight-stock rebalancing with discrete lots, nonlinear transaction costs and investment constraints; reported within 5% of optimal adjusted returns in an **idealized simulator**.
- Relevant to financial formulation and rebalancing; not real-hardware degradation measurements.
- Source: https://arxiv.org/abs/1911.05296.

### Mugel et al. (2022), *Dynamic Portfolio Optimization with Real Datasets Using Quantum Processors and Quantum-Inspired Tensor Networks*, Physical Review Research 4:013006

- Uses IBM VQE, D-Wave quantum annealing, classical solvers and tensor networks for dynamic portfolios and transaction costs with real multi-year data; not an IBM QAOA depth study.
- Strong precedent for comparing several financial evaluation metrics and explicitly avoiding claims that minimizing the mathematical cost equals maximizing return or Sharpe ratio.
- Source: https://doi.org/10.1103/PhysRevResearch.4.013006.

## Suitable statement for paper's Related Work / Discussion

> Studies of QAOA for portfolio optimization have demonstrated strong dependence on circuit depth, mixer design, variational parameter selection, problem structure and hardware noise. Faryad (2026) observed that measured approximation ratios for an eight-asset, cardinality-constrained portfolio improved from p=1 to p=2 on IBM fez but deteriorated beyond p=3, whereas the ideal ratios continued increasing. Brandhofer et al. (2023) similarly documented depth- and mixer-dependent sensitivity under simulated depolarizing noise. Our experiments address a distinct cash-aware ETF rebalancing formulation with transaction-cost terms and report a reversal between noiseless and real-hardware depth rankings already at p=2 in both entangling scenarios on IBM Marrakesh. In a zero-interaction control that transpiles to zero two-qubit gates, the depth rankings are approximately equal. These observations are consistent with hardware-resource sensitivity, but they do not establish a causal gate-noise mechanism or a quantum computational advantage.

## Recommended next analysis and caveats before submission

1. Add a simple **same-shape gamma=0 / uniform control** on all depths, ideally at least once per calibration window, and verify whether scrambling induces a biased distribution at the true optimum.
2. If feasible, sample a few of the existing frozen circuits on later days and **hold physical layout fixed** to measure drift and isolate layout effects. Avoid changing the 28-job primary preregistered set; designate any new runs robustness-only.
3. Check Qiskit bit order, readout mapping and permutation, especially because physical layouts changed. Cross-check one raw count file against the exact objective enumeration independently.
4. Report exact baseline, ideal probability, shot-only Wilson intervals, *job-level* paired differences and exploratory bootstrap uncertainty separately. All same-day jobs are not independent calibration observations.
5. Distinguish exact-optimum hit probability, mean objective, most probable measured solution, best-of-1024 success and estimated portfolio allocation; these answer different questions.
6. Report the U8/256-state classical exact solution and SA success as a strong *non-quantum-advantage* baseline.
7. Interpret financial objective differences in model units, not directly as basis points of realized investment return.
8. Consider a carefully identified subset of fixed-layout jobs to assess layout sensitivity; avoid post hoc exclusion without full disclosure.

## Included reproducible graphics

- `figures/01_ideal_vs_hardware.png`: exactly matched metric P(opt), by scenario/depth, ideal vs measured.
- `figures/02_paired_job_differences.png`: each IBM job's p=1 minus p=2 difference.
- `figures/03_objective_gaps.png`: expected objective gap to exact classical optimum.
- `figures/04_total_variation_distance.png`: output-distribution distance to noiseless QAOA.
- `figures/05_ideal_probability_retained.png`: hardware probability divided by ideal probability.
- `figures/06_faryad_2026_depth_scan.png`: separate metric (approximation ratio), reproducing published Table 6 values as a labeled reference chart.

Reproduce figures using `python regenerate_s7_figures.py --input results/S6_3/analysis --output results/S7` after copying the script to the project root.
