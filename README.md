# QAOA Portfolio Lab

**Cash-aware ETF portfolio optimization with classical benchmarks and real quantum hardware**

Research repository for a controlled evaluation of the **Quantum Approximate Optimization Algorithm (QAOA)** applied to a discrete multi-asset ETF portfolio. The model combines Markowitz mean–variance optimization, transaction costs, and a residual cash position earning a risk-free return.

**Research status:** Experimental design / implementation in progress  
**Framework version:** QPO Master Research Framework — **S1 v1.4** (working specification)  
**Primary target:** QAIO 2027 — submission planned for **December 3, 2026**  
**Lab preview:** **December 11, 2026**  
**Fallback target:** QUANTICS 2027 — submission planned for **March 25, 2027** (reconfirm official call and deadline before submission)

> **Scope and contribution.** We do **not** claim to have invented QUBO portfolio optimization, cash-aware allocation, transaction-cost modeling, or hardware QAOA. These have prior precedents. Our intended contribution is a **reproducible, controlled real-hardware experiment** asking how reliably QAOA recovers financially meaningful portfolio decisions, relative to exact classical solutions, under changes in risk aversion, transaction costs, circuit depth, and noise. No quantum advantage is assumed.

---

## 1. Research question and objectives

**Primary research question**

> How accurately and reliably can gate-based QAOA optimize a transaction-cost-aware ETF portfolio with residual risk-free cash on real quantum hardware, compared with exact classical optimization?

We aim to measure:

1. **Optimality:** How often does QAOA sample the exact optimum or a near-optimal ETF portfolio?
2. **Financial sensitivity:** Does it reproduce the correct changes in allocation as risk aversion or trading costs vary?
3. **Cash allocation:** Can the method distinguish an economically optimal cash position, including an all-cash portfolio?
4. **Hardware effects:** How do noise, shot count, and circuit depth affect solution quality and financial decisions?
5. **Practical cost:** What are the circuit, shot, job, and wall-clock costs of collecting usable results?

These are hypotheses to test, **not** expected positive findings.

---

## 2. Master research workflow (S1–S8)

The numbered stages are our **permanent project reference**. Use labels such as `S3` (QUBO/Ising) or `S5` (QAOA) in notebooks, issues, figures, discussions, and manuscript drafts.

```mermaid
flowchart TD
    S1["S1 · Financial data & experiment specification<br/>8 ETFs · 2005–2025 history · 2012–2025 tests<br/>risk-free rate · expected returns · covariance"]
    S2["S2 · Portfolio optimization<br/>Binary ETF selection · 12.5% blocks<br/>residual cash · variance · transaction costs"]
    S3["S3 · QUBO & Ising transformation<br/>Q matrix · Pauli-Z / ZZ · cost Hamiltonian<br/>energy-equivalence unit tests"]
    S4["S4 · Classical benchmarks<br/>Exact enumeration · simulated annealing<br/>random-sampling control"]
    S5["S5 · Quantum method<br/>QAOA p=1,2 · cost/mixer layers<br/>COBYLA parameter tuning · simulation"]
    S6["S6 · Physical quantum execution<br/>IBM QPU · transpilation · shots<br/>job IDs · bitstring counts · noise controls"]
    S7["S7 · Experimental comparisons<br/>optimality gap · success probability<br/>cash/turnover decisions · uncertainty · cost"]
    S8["S8 · Research dissemination<br/>QAIO submission / QUANTICS backup<br/>December 11 laboratory presentation"]
    S1 --> S2 --> S3
    S3 --> S4
    S3 --> S5 --> S6
    S4 --> S7
    S6 --> S7
    S7 --> S8
```

### Stage deliverables

| Stage | Question | Methods / algorithms | Expected deliverables |
|---|---|---|---|
| **S1 — Data** | Which investable assets and inputs are used? | Adjusted/total-return data, 2005–2025 archive, 60-month rolling windows, Treasury-bill benchmark, ETF inception and proxy checks | Validated data, assumptions, scenario registry |
| **S2 — Portfolio model** | What is an economically valid decision? | Binary ETF blocks, cash residual, Markowitz mean–variance, turnover cost | Objective and allocation-identity tests |
| **S3 — QUBO/Ising** | How is the financial objective encoded in a circuit? | QUBO algebra, Pauli-Z mapping, Hamiltonian construction | Q matrix, Ising coefficients, exhaustive energy equivalence |
| **S4 — Classical baselines** | What is the true optimum and how hard is the problem? | Exact enumeration, simulated annealing, random feasible sampling | Ground truth for all tested cases and baseline distributions |
| **S5 — QAOA** | Can a hybrid quantum/classical procedure favor better portfolios? | QAOA cost and mixer operators, p=1/2, COBYLA, noiseless/noisy simulations | Parametrized circuits, optimization traces, simulation results |
| **S6 — Hardware** | What survives execution on a real processor? | Qiskit Runtime / Sampler, hardware-aware transpilation, repeated shots and controls | Backend metadata, job IDs, raw counts, circuit metrics |
| **S7 — Results** | What did the device achieve, including financial relevance? | Exact optimization gaps, success probabilities, confidence intervals, cash/turnover diagnostics | Tables, plots, ablation comparisons, limitations |
| **S8 — Publication** | Can the claims be verified and reproduced? | Manuscript drafting, related work, reproducibility audit | Conference paper, slides, public code and experiment log |

### Three distinct optimization layers

- **Portfolio decision optimization (`S2–S4`):** choose a binary portfolio `x` that minimizes the financial objective.
- **Quantum approximate optimization (`S5–S6`):** use a QAOA circuit to produce a distribution over portfolio bitstrings.
- **Classical QAOA parameter optimization (`S5`):** tune circuit angles `gamma` and `beta` using COBYLA (or an optional alternative). COBYLA **does not directly choose ETF holdings**.

---

## 3. S1 v1.4 — Financial data and investment universe

### 3.1 Proposed eight-ETF universe

| Symbol | Exposure | Role |
|---|---|---|
| `SPY` | U.S. large-cap equity | Core equity exposure |
| `IWM` | U.S. small-cap equity | Equity size diversification |
| `VEA` | Developed ex-U.S. equity | Geographic diversification |
| `VWO` | Emerging-market equity | Emerging-market exposure |
| `IEF` | Intermediate U.S. Treasuries | Duration / government-bond exposure |
| `LQD` | Investment-grade corporate bonds | Credit / rates exposure |
| `TIP` | U.S. inflation-protected Treasuries | Real-rate / inflation-linked exposure |
| `VNQ` | U.S. listed real estate | REIT exposure |

**Data policy:** Use USD-denominated, distribution-adjusted **total returns**, validate ETF inception/history and gaps, and document the data source and adjustment method. Some exposures overlap; the covariance matrix captures co-movements rather than assuming independence. The list is provisional until source availability and quality checks pass.

### 3.2 Estimation and evaluation design

| Element | Working assumption |
|---|---|
| Historical archive | **2005–2025** monthly total returns; retain each ETF’s full *available* history without inventing pre-inception observations |
| Primary experimental period | **2012–2025**, conditional on a validated common history and full prior estimation window for all eight ETFs |
| Estimation window | Trailing 60 months; no forward-looking inputs |
| Return estimate | Historical mean of monthly ETF total returns |
| Risk estimate | Sample covariance matrix of monthly returns |
| Risk-free proxy | Three-month U.S. Treasury bill benchmark; convert consistently to monthly return |
| Base currency | USD |
| Rebalance frequency | Monthly framework; limited pre-specified evaluation dates for initial conference study |
| Initial holdings | Explicit binary previous portfolio for each experiment |
| Evaluation | In-sample optimizer diagnostics and strictly subsequent out-of-sample returns where available |

**Guardrails:** Avoid look-ahead bias; align all observations by date; use consistent monthly units for expected returns, covariance, risk-free return, and costs. Prefer pre-specified test dates, not dates chosen because they produce attractive results. Confirm the first valid rebalance date from actual available prices and 60 prior monthly returns; **2012 is a target, not a guaranteed starting date**.

#### 3.2.1 Historical regimes and optional 2008 crisis extension

Preserve the entire 2005–2025 archive to cover the pre-crisis period and subsequent regimes. The **primary, directly observed ETF study** will use 2012–2025 (or the first later date for which every selected ETF has a complete 60-month estimation window). This permits comparisons across market environments including the COVID-19 shock and the 2022 rate/inflation period.

The **2008–2009 global financial crisis** is a *conditional secondary experiment*, not part of the primary ETF backtest by default. Several selected ETFs did not trade throughout the required pre-crisis estimation window. A valid out-of-sample 2008 exercise therefore requires separately sourced, contemporaneously available historical index or investable-fund proxies with sufficient pre-2008 history. For every proxy, document the source, mapped ETF exposure, currency, total-return conventions, inception and availability dates, fee/tracking assumptions, and comparability limitations. Never present proxy performance as actual ETF returns.

Do not splice pre-inception proxy values onto ETF prices silently. Maintain separate **observed-ETF** and **proxy-based crisis** datasets, with separate estimates, results and labels. Defer the crisis study if proxy validation would jeopardize the December conference deliverables.

### 3.3 Binary portfolio policy: Option C (primary model)

We have **eight ETF decision variables**, each encoded with one qubit:

- `x_i = 1`: allocate **12.5%** of capital to ETF `i`.
- `x_i = 0`: allocate **0%** to ETF `i`.

Define ETF weights and cash residual:

$$
w_i=\frac{x_i}{8},\qquad
w_{\mathrm{cash}}=1-\frac{1}{8}\sum_{i=1}^{8}x_i.
$$

The full-investment identity is automatic:

$$
\sum_{i=1}^{8}w_i+w_{\mathrm{cash}}=1.
$$

**Examples:**

| Number of selected ETFs | ETF allocation | Residual cash |
|---:|---:|---:|
| 0 | 0% | 100% |
| 2 | 25% | 75% |
| 4 | 50% | 50% |
| 6 | 75% | 25% |
| 8 | 100% | 0% |

The residual cash earns the assumed risk-free return over the holding period. It requires **no extra qubit**. All `2^8 = 256` bitstrings correspond to valid portfolios, so **no cardinality penalty is needed in the primary model**.

**Limitations:** Holdings are quantized in 12.5% blocks and cannot take arbitrary continuous weights. The cash return is modeled as deterministic over the evaluation horizon. Cash is not a ninth selectable ETF. An all-cash optimum is allowed and should be correctly detected.

### 3.4 Buy, sell, and hold from binary states

The QAOA bits describe **target ETF holdings**, not three separate action states. With previous holdings `x_i^prev`:

| Previous | Target | Action |
|---:|---:|---|
| 0 | 0 | Stay out |
| 0 | 1 | Buy a 12.5% allocation |
| 1 | 0 | Sell a 12.5% allocation |
| 1 | 1 | Hold |

The base model assumes previous holdings are also representable using the same 12.5% binary blocks; departures from this assumption require a more general turnover formula.

---

## 4. S2 — Financial objective (cash-aware Markowitz)

Let:

- `x ∈ {0,1}^8`: selected ETFs;
- `mu ∈ R^8`: expected **monthly** total returns;
- `Sigma ∈ R^(8×8)`: covariance matrix of monthly returns;
- `r_f`: risk-free **monthly** return;
- `lambda ≥ 0`: risk aversion, with units/scaling specified in experiments;
- `tau ≥ 0`: one-way trading cost rate per dollar traded;
- `x^prev ∈ {0,1}^8`: previous ETF holdings.

For the chosen fixed-block policy, expected portfolio return is

$$
\mathbb{E}[R_p]
=r_f+\frac18(\mu-r_f\mathbf{1})^\top x,
$$

and portfolio variance is

$$
\sigma_p^2=\frac{1}{64}x^\top\Sigma x.
$$

The **optimization objective**, omitting the constant `-r_f` (which does not change the minimizer), is

$$
\boxed{
C(x)=
-\frac18(\mu-r_f\mathbf{1})^\top x
+\frac{\lambda}{64}x^\top\Sigma x
+\frac{\tau}{8}\sum_{i=1}^{8}|x_i-x_i^{\mathrm{prev}}|
}
$$

This model simultaneously accounts for expected **excess return**, portfolio **variance**, and ETF **turnover costs**. Portfolio volatility `sigma_p`, Sharpe ratio, and return net of costs are computed as reported metrics; **variance**, not volatility, enters the quadratic objective.

The turnover term counts executed changes in ETF allocation. The model does not separately charge for cash movements; transaction costs are incurred on ETF trading. If a portfolio goes to all cash, selling previously held ETFs still incurs trading costs.

**Important modeling caveat:** `lambda` must be calibrated and documented, as return and variance have different scales. `tau` must be consistent with the modeled rebalancing horizon. A high cash allocation is a financial property of the objective, not proof of quantum performance.

---

## 5. S3 — From binary objective to a quantum Hamiltonian

### 5.1 Why this is a QUBO

For known previous holdings and binary target decisions:

$$
|x_i-x_i^{\mathrm{prev}}|
=x_i^{\mathrm{prev}}+(1-2x_i^{\mathrm{prev}})x_i.
$$

The transaction-cost expression is therefore **linear in `x` plus a constant**, while the covariance term is quadratic. We can rewrite the objective as a QUBO:

$$
C(x)=x^\top Qx+c_0.
$$

The matrix `Q` and offset `c_0` are implementation artifacts, **not new optimization methods**. Different software libraries use different diagonal/upper-triangular conventions, so we will validate every encoding against the original financial objective.

### 5.2 QUBO-to-Ising mapping

Map each classical binary variable to the Pauli-Z basis:

$$
x_i\mapsto\frac{I-Z_i}{2}.
$$

This produces a diagonal **cost Hamiltonian** `H_C`, composed of constant, `Z_i`, and `Z_i Z_j` terms. Each computational-basis state `|x⟩` must have an energy equal to `C(x)` **up to a documented constant offset**.

**Required S3 tests:**

1. Every portfolio's ETF weights plus cash equal 100%.
2. All 256 bitstrings produce identical financial costs via direct calculation and the QUBO (within tolerance).
3. All 256 Ising basis-state energies equal the QUBO costs up to the stated constant.
4. The exact argmin is unchanged by the transformation.
5. All-cash and previously-held all-cash states receive the correct cost and turnover treatment.

---

## 6. S4 — Classical reference algorithms

**Exact enumeration — primary ground truth.** Evaluate all 256 portfolios and identify the true optimum (including ties), associated returns, volatility, cash weight, and turnover. This is computationally trivial at eight assets, which is an advantage for rigorous validation; it is **not** a scale at which quantum advantage is expected.

**Simulated annealing — classical heuristic.** Test a standard stochastic optimizer of the same QUBO, with documented random seeds and runtime/evaluation budgets. Assess how often it reaches the exact optimum.

**Random bitstring baseline.** Sample portfolios without using cost information to establish a simple control distribution. In Option C, every sampled bitstring is financially feasible, although not necessarily attractive.

Use these to distinguish **good absolute portfolio quality** from **good quantum-algorithm performance**.

---

## 7. S5 — QAOA: quantum circuit and classical parameter optimizer

For `n=8`, start in uniform superposition `|+⟩^⊗8`. Each QAOA layer alternates:

- **Cost unitary:** `U_C(gamma) = exp(-i gamma H_C)`, encoding the portfolio's objective into phases.
- **Mixer unitary:** `U_M(beta) = exp(-i beta H_M)`, where the baseline mixer is `H_M = sum_i X_i`.

The depth `p` is the number of alternating cost/mixer layers; baseline experiments use **`p=1` and `p=2`**. Measurement yields a portfolio bitstring, not a continuous weight vector.

A **classical optimizer (initially COBYLA)** adjusts the angles `gamma` and `beta` to minimize a sample-based estimate of expected cost. Parameter optimization is a distinct problem from choosing the portfolio itself.

### Planned optimization procedure

1. Build `H_C` from the validated QUBO and an X mixer.
2. Run noiseless statevector/sampling simulation at `p=1`, then `p=2`.
3. Tune angles with COBYLA using documented initialization, bounds/conventions, seeds, and evaluation budgets.
4. Check noisy simulation using a documented device-inspired noise model where feasible.
5. Freeze a small number of pre-specified circuit/angle configurations for the real-QPU study.

**Optional extension:** SPSA or batched pattern search for noisy, queue-mediated quantum evaluations, after the baseline is established. Do not conflate improvements in classical angle tuning with a new portfolio optimization formulation.

---

## 8. S6 — Real quantum hardware protocol

Primary execution platform: **IBM Quantum via Qiskit Runtime** (with a possible qBraid pathway if appropriate access is available).

Record for each experiment:

- Backend name, calibration timestamp or snapshot, relevant coupling information, and SDK/runtime versions.
- Circuit depth before/after transpilation, physical qubit layout, one-/two-qubit gate counts, and measurement map.
- QAOA depth, angle parameters, `lambda`, `tau`, return-estimation date, prior holdings, and random seeds.
- Shots, IBM job IDs, job status, submission/completion timing, and raw bitstring counts.
- Any readout mitigation, post-processing, or omitted/discarded runs, fully disclosed.

**Controls:** Repeat at least one fixed circuit to assess drift; compare with noiseless predictions and a clearly defined uninformative/random control. Pre-register the key configurations before hardware runs if possible. Avoid claiming real-hardware performance from simulator-only evidence.

The quantum program must **measure bitstrings and evaluate their actual financial costs**, not interpret a single expected energy as an investable portfolio.

---

## 9. S7 — Experimental comparisons, metrics, and hypotheses

### Primary factorial variables

| Factor | Planned levels | Scientific purpose |
|---|---|---|
| Risk aversion `lambda` | Low / medium / high | Test cash/risk trade-offs |
| Trading cost `tau` | Zero / moderate / high | Test rebalancing/turnover sensitivity |
| QAOA depth `p` | 1 / 2 | Test expressiveness versus noise |
| Execution environment | Noiseless / noisy / real hardware | Attribute device-related degradation |
| Historical rebalance date | Pre-specified dates within validated 2012–2025 primary period | Check sensitivity to market regime/data |

A complete grid may be too expensive on real hardware. Evaluate a wider grid classically and in simulation, then a **pre-specified reduced subset** on the QPU within available access/budget. Report which cells were run and which were not.

### Primary outcome measures

- **Best-sampled cost gap:** `C(best_measured) - C(exact_optimum)`; report both absolute and a consistently normalized gap when meaningful.
- **Success probability:** fraction of shots returning an exact optimal bitstring (include ties); optionally probability within an `epsilon` cost tolerance.
- **Expected sampled objective:** mean cost across measured bitstrings (with sampling uncertainty).
- **Financial decision deviation:** absolute cash-weight difference, turnover difference, differences in estimated return and volatility relative to the exact-optimal portfolio.
- **Robustness:** variability across runs, circuit depth, parameter initializations, and data scenarios.
- **Resource usage:** shots, evaluations, submitted jobs, transpiled depth/two-qubit gates, and observed wall-clock time.

Avoid an unqualified approximation ratio when objective values can be negative or have arbitrary constant offsets. Prefer cost gaps and success probabilities.

### Testable hypotheses (not conclusions)

- **H1:** Physical noise lowers QAOA optimization quality relative to matched noiseless execution.
- **H2:** The classical optimum changes across risk-aversion and trading-cost scenarios; real QAOA may fail to reproduce some transitions.
- **H3:** QAOA's probability of recovering correct cash exposure depends on its energy landscape and circuit settings.
- **H4:** A deeper QAOA circuit does not necessarily improve performance on noisy quantum hardware.

### Secondary comparison: cardinality-constrained portfolios

Keep the earlier formulation as a controlled **secondary diagnostic**, rather than replacing the main model:

| Model | Policy | Cash | What it tests |
|---|---|---|---|
| **A — Main** | 0–8 ETFs × 12.5% | Residual 0–100% | Cash-aware, no cardinality penalty |
| **B — Fixed cardinality, same blocks** | Exactly 4 ETFs × 12.5% | Always 50% | Feasible-set restriction and penalty effects |
| **C — Fully invested conventional reference** | Exactly 4 ETFs × 25% | 0% | Different investment policy; contextual comparator |

**Interpretation warning:** Models A, B, and C do **not** optimize the same feasible universe or identical exposure policy. Differences in cash, risk, and return do not by themselves establish quantum superiority or a clean effect of constraint penalties. For a pure encoding/penalty experiment, compare implementations with a **matched feasible objective**.

---

## 10. Manuscript structure (mapped to workflow)

1. **Introduction and related work:** Background, financial motivation, precise gap, falsifiable research question, prior quantum portfolio work.
2. **ETF portfolio specification and objective (`S1–S2`):** Data, residual cash identity, binary allocations, mean–variance and trading costs.
3. **QUBO/Ising and optimization methods (`S3–S5`):** Transformations, exact/simulated-annealing baselines, QAOA circuit, classical angle tuning.
4. **Experimental design and hardware (`S6`):** Dataset partitions, pre-specified scenarios, QPU, shots, cost controls and reproducibility.
5. **Results (`S7`):** Exact optimality gaps, distributions, financial decision consistency, noise/circuit-depth sensitivity, classical comparisons.
6. **Discussion and conclusion (`S7–S8`):** Interpretation, non-advantage caveat, limitations, reproducibility and extensions.

**Candidate title:** *Cash-Aware ETF Portfolio Rebalancing with QAOA: An Experimental Study on Real Quantum Hardware*

A follow-on **Financial Analysts Journal** study, if justified and permitted under journal prior-publication rules, would require a **substantially new contribution**, including broader out-of-sample portfolio evaluation, realistic execution assumptions, and stronger continuous-weight classical comparisons—not merely a revised conference manuscript.

---

## 11. Research timetable and decision gates

| Date / phase | Milestone | Evidence required |
|---|---|---|
| **Nov 9–12, 2026** | S1–S2: lock financial formulation and scenario definitions | 2005–2025 archive plan, verified inception dates, primary 2012–2025 window, cash and transaction-cost identities |
| **Nov 13–16** | S3–S4: QUBO plus exact benchmarks | 256-bitstring consistency tests; exact optima; annealing baseline |
| **Nov 17–21** | S5: QAOA simulation | Working circuits, COBYLA traces, p=1/2 comparison |
| **Nov 22** | **QAIO go/no-go review** | Validated simulation, coherent claim, hardware access and a credible path to submission |
| **Nov 22–26** | S6: targeted real IBM QPU runs | Real job IDs, raw counts, controls and reproducibility log |
| **Nov 27–30** | S7: analysis | Verified comparisons, plots, uncertainty, honest limitations |
| **Dec 1–3** | S8: finalize and submit **QAIO 2027** if ready | Complete manuscript with actual supporting evidence |
| **Dec 11** | **Lab presentation** | 5–7 slide preview: submitted findings *or* defensible work in progress |
| **Mar 25, 2027** | **QUANTICS 2027 fallback** | Expanded, mature conference submission if QAIO was missed; verify deadline |

**Go/no-go principle:** A rigorous preliminary study for the lab and a later QUANTICS submission are preferable to rushing unsupported conclusions into the December conference deadline.

---

## 12. Proposed repository structure

The following is a **planned layout**; directories or scripts should not be assumed to exist until implemented.

```text
qaoa-portfolio-lab/
├── README.md
├── pyproject.toml               # planned Python dependencies and tooling
├── .gitignore
├── configs/
│   ├── universe.yaml            # ETF list and market-data settings
│   └── experiments.yaml         # scenario registry and optimizer settings
├── data/
│   ├── raw/                     # external data, if licensing allows local storage
│   └── processed/               # validated derived monthly returns
├── notebooks/
│   ├── 01_S1_data_and_returns.ipynb
│   ├── 02_S2_financial_objective.ipynb
│   ├── 03_S3_qubo_ising.ipynb
│   ├── 04_S4_classical_benchmarks.ipynb
│   ├── 05_S5_qaoa_simulation.ipynb
│   ├── 06_S6_ibm_hardware.ipynb
│   └── 07_S7_results.ipynb
├── src/qpo/
│   ├── data.py
│   ├── portfolio.py
│   ├── qubo.py
│   ├── classical.py
│   ├── qaoa.py
│   ├── hardware.py
│   └── metrics.py
├── tests/
│   ├── test_portfolio_budget.py
│   ├── test_qubo_energy_equivalence.py
│   └── test_exact_solver.py
├── experiments/
│   ├── manifests/               # immutable run definitions
│   └── logs/                    # QPU job metadata, counts, audit trail
├── results/
│   ├── tables/
│   └── figures/
├── paper/
│   └── outline.md
└── slides/
    └── lab_2026-12-11/
```

### Reproducibility and security

- Store **experiment parameters, versions, seeds, backend metadata and job IDs** with each result.
- Keep raw count data in a format that permits independent recomputation of every plot.
- **Never commit IBM API keys, cloud credential files, tokens, or `.env` secrets**. Use environment variables or local credential storage excluded by `.gitignore`.
- Respect market-data licensing before publishing raw prices; public notebooks may download reproducible data instead.
- Clearly tag simulated results versus results actually obtained on a physical quantum processor.

---

## 13. Learning path (theory alongside implementation)

| Study topic | Linked stage | Target understanding |
|---|---|---|
| Classical optimization and binary decisions | S2 / S4 | Objective, constraints, search space and exact optima |
| Quadratic binary objectives | S3 | Derive `Q` and validate the turnover linearization |
| QUBO-to-Ising transformation | S3 | Why `x = (I-Z)/2` maps costs to energies |
| QAOA mechanics | S5 | Cost unitary, mixer, interference, `gamma`, `beta`, layers |
| Classical optimizers in the QAOA loop | S5 | COBYLA versus SPSA or batched pattern search |
| Real QPU limitations | S6 | Shot noise, transpilation, device noise, queue costs |
| Scientific benchmarking | S7 | Ground truth, controlled comparisons, uncertainty and limits |

**Rule:** Understand and unit-test each mathematical transformation before running expensive hardware experiments.

---

## 14. Selected prior work and references

These are relevant **precedents**, not claims of novelty:

1. **Mugel et al. (2022)** — *Dynamic portfolio optimization with real datasets using quantum processors and quantum-inspired tensor networks.* [Physical Review Research 4, 013006](https://doi.org/10.1103/PhysRevResearch.4.013006).
2. **Xu et al. (2023)** — *Dynamic Asset Allocation with Expected Shortfall via Quantum Annealing.* [Entropy 25(3), 541](https://www.mdpi.com/1099-4300/25/3/541). ETF-related quantum annealing precedent.
3. **Brandhofer et al. (2023)** — *Benchmarking Portfolio Optimization with QAOA.* [Quantum Information Processing](https://doi.org/10.1007/s11128-022-03766-5).
4. **Faryad (2026)** — *Batched pattern search for QAOA parameter optimization on cloud-accessed quantum hardware.* [arXiv:2609.13669](https://arxiv.org/abs/2609.13669). Real IBM QAOA and job-budget comparison.
5. **Quantum Optimization Benchmarking Library (2026)** — [Nature Computational Science article](https://www.nature.com/articles/s43588-026-00991-1). Includes financial benchmark formulations with practical features including transaction costs and uninvested cash.

Review source articles and bibliographic metadata again when writing the formal manuscript. An initial literature search has **not** established that the proposed combined experiment is unprecedented; it establishes only that the contribution must lie in a specific, careful comparison and its evidence.

---

## 15. Definition of done for the first conference paper

- [ ] Data are reproducible, aligned, and free from known look-ahead leakage; ETF inception dates and 60-month lookback eligibility are validated.
- [ ] The 2005–2025 historical archive is preserved; primary 2012–2025 ETF evidence is kept separate from any optional proxy-based 2008–2009 crisis experiment.
- [ ] Cash plus ETF allocations equal 100% for all 256 bitstrings.
- [ ] QUBO/Ising transformations reproduce the original objective for all bitstrings.
- [ ] Exact classical optimum and secondary benchmarks are documented for each experimental scenario.
- [ ] QAOA parameter optimization is reproducible in noiseless simulation.
- [ ] At least one complete, verified physical quantum experiment has raw counts, job IDs, and controls.
- [ ] Hardware-versus-classical results include uncertainty and clear cost/quality measurements.
- [ ] Paper accurately distinguishes established techniques from its empirical contribution.
- [ ] Limitations and any missing experiments are explicit; no unsupported quantum-advantage claim is made.
- [ ] A 5–7 slide laboratory presentation is ready for December 11.

---

**Project convention:** `QPO S1 v1.4` is the current working financial specification; `S1–S8` are stable workflow labels. Scope changes should be recorded explicitly in the repository rather than silently replacing earlier assumptions.

**Scope change log**

- **S1 v1.4 (2026-11-09):** Extended the data archive to 2005–2025; identified 2012–2025 as the primary ETF experimental period subject to complete 60-month lookback eligibility; reserved a distinct, proxy-validated 2008–2009 crisis analysis as optional. No changes to the eight-ETF/residual-cash decision model or S2–S8 workflow.
- **S1 v1.3:** Established the eight-ETF, 12.5%-block, cash-aware Markowitz/QAOA study and controlled experimental design.
