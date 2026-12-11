# Unit Commitment and Economic Dispatch Optimization via Mixed-Integer Programming (MILP)

## Overview

The **Unit Commitment and Economic Dispatch (UCED)** problem determines the optimal hourly commitment and power output schedule for a fleet of thermal generating units over a planning horizon (typically 24 hours) to satisfy hourly demand at minimum operating cost while respecting physical and system security constraints.

In thermal power operation, scheduling decisions involve significant combinatorial and economic trade-offs:
1. **Operational Inertia and Transition Costs:** Starting up or shutting down generating units entails start-up costs, ramp-rate limits, and minimum up-time requirements to protect equipment integrity.
2. **Heterogeneous Fleet Economics:** Base-load units typically offer lower variable costs with higher start-up costs and slower flexibility, whereas peaking units offer faster response and lower start-up costs at higher marginal generation cost.
3. **System Security:** The grid must maintain spinning reserve capacity across every hour to absorb demand fluctuations or unexpected contingencies.

This project implements a **Mixed-Integer Linear Programming (MILP)** model in Python using **Pyomo** and **HiGHS**, benchmarks it against a **Feasible Heuristic Baseline**, and validates its robustness across 100 synthetic demand scenarios via a standalone Monte Carlo simulation (`monte_carlo_simulation.py`).

---

## Repository Structure

```text
├── data/
│   ├── generators.csv                  # Generator technical parameters and costs
│   └── demand_profile.csv              # Hourly demand profile [MW]
├── outputs/
│   ├── comparison_summary.csv          # Benchmark metrics: Feasible Baseline vs. MILP
│   ├── dispatch_results.csv            # Hourly MILP dispatch, reserve, and unit status
│   ├── dispatch_comparison.png         # Hourly dispatch and spinning reserve comparison
│   └── benchmark_impact.png            # Cost breakdown and reliability metrics
├── outputs_monte_carlo/
│   ├── monte_carlo_scenarios.csv       # Scenario-level Monte Carlo results
│   ├── monte_carlo_summary.csv         # Aggregate statistical summary across scenarios
│   └── monte_carlo_analysis.png        # Demand regimes, savings distribution, and regime impact
├── src/
│   ├── __init__.py
│   ├── data_loader.py                  # Input CSV loading and schema validation
│   ├── model.py                        # Pyomo MILP formulation and HiGHS solver
│   ├── benchmark.py                    # Feasible heuristic baseline and schedule auditor
│   └── visualization.py                # Matplotlib comparative charts
├── monte_carlo_simulation.py           # Standalone Monte Carlo scenario generator and evaluator
├── main.py                             # Main CLI execution script
└── README.md                           # Technical documentation
```

---

## Tech Stack

- **Language:** Python 3.10+
- **Algebraic Modeling:** Pyomo
- **MILP Solver:** HiGHS (`appsi_highs`)
- **Data & Simulation:** Pandas, NumPy
- **Visualization:** Matplotlib

---

## Mathematical Formulation

### Sets and Indices
- $t \in \mathcal{T}$: Hourly periods of the planning horizon ($t = 1, \dots, H$, where $H = 24$).
- $g \in \mathcal{G}$: Set of thermal generating units.

### System Parameters
- $D_t$: Active power demand at hour $t$ [MW].
- $Pmin_g, Pmax_g$: Minimum and maximum technical power limits of unit $g$ [MW].
- $Cvar_g$: Variable generation cost of unit $g$ [\$/MWh].
- $Cfix_g$: Fixed no-load operating cost of unit $g$ [\$/h].
- $Cstart_g$: Start-up cost of unit $g$ [\$].
- $RU_g, RD_g$: Ramp-up and ramp-down limits of unit $g$ [MW/h].
- $UT_g$: Minimum consecutive up-time of unit $g$ [hours].
- $\alpha$: System spinning reserve requirement factor (default $\alpha = 0.10$).

### Decision Variables
- $p_{g,t} \in \mathbb{R}_{\ge 0}$: Active power output of unit $g$ at hour $t$ [MW].
- $r_{g,t} \in \mathbb{R}_{\ge 0}$: Spinning reserve provided by unit $g$ at hour $t$ [MW].
- $u_{g,t} \in \{0, 1\}$: Binary commitment status variable ($1$ if online, $0$ if offline).
- $v_{g,t} \in \{0, 1\}$: Binary start-up variable ($1$ if unit $g$ starts up at hour $t$).

### Objective Function

Minimize total operating cost across all generators and hours, summing fixed no-load costs, variable generation costs, and start-up costs:

$$\min \sum_{t \in \mathcal{T}} \sum_{g \in \mathcal{G}} \left( Cfix_g \cdot u_{g,t} + Cvar_g \cdot p_{g,t} + Cstart_g \cdot v_{g,t} \right)$$

### Model Constraints

1. **Power Balance (Demand Satisfaction):**
   $$\sum_{g \in \mathcal{G}} p_{g,t} = D_t \quad \forall t \in \mathcal{T}$$

2. **Spinning Reserve Requirement:**
   $$\sum_{g \in \mathcal{G}} r_{g,t} \ge \alpha \cdot D_t \quad \forall t \in \mathcal{T}$$

3. **Capacity and Minimum Output Limits:**
   $$
   \begin{aligned}
   p_{g,t} + r_{g,t} &\leq Pmax_g \cdot u_{g,t} && \forall g \in \mathcal{G}, \forall t \in \mathcal{T} \\
   Pmin_g \cdot u_{g,t} &\leq p_{g,t} && \forall g \in \mathcal{G}, \forall t \in \mathcal{T}
   \end{aligned}
   $$
4. **Start-Up Logic:**
   $$v_{g,1} \ge u_{g,1}, \qquad v_{g,t} \ge u_{g,t} - u_{g, t-1} \quad \forall g \in \mathcal{G}, \forall t \in \mathcal{T} \setminus \{1\}$$

5. **Minimum Up-Time:**
   $$\sum_{\tau = t}^{t + UT_g - 1} u_{g,\tau} \ge UT_g \cdot v_{g,t} \quad \forall g \in \mathcal{G}, \forall t \in \{1, \dots, H - UT_g + 1\}$$

6. **Ramp-Up and Ramp-Down Limits:**
   $$
   \begin{aligned}
   (p_{g,t} + r_{g,t}) - p_{g,t-1} &\le RU_g && \forall g \in \mathcal{G}, \forall t \in \mathcal{T} \setminus \{1\}\\
   p_{g,t-1} - p_{g,t} &\le RD_g && \forall g \in \mathcal{G}, \forall t \in \mathcal{T} \setminus \{1\}
   \end{aligned}
   $$

---

## Feasible Heuristic Baseline

Rather than comparing the MILP against a naive myopic dispatch that violates physical constraints, `src/benchmark.py` implements a **Start-Up-Aware Feasible Heuristic Baseline** designed to produce physically valid schedules:
- **Look-Ahead Commitment & Lead Time:** Scans a short look-ahead window (default 2 hours) and pre-commits units ahead of steep demand ramps according to each unit's start-up lead time.
- **Minimum Up-Time Locking:** Locks newly committed units online for at least $UT_g$ consecutive hours to prevent premature shutdowns.
- **Ramp-Safe Merit-Order Dispatch:** Allocates active power by ascending variable cost within hourly ramp-up/ramp-down and $[Pmin_g, Pmax_g]$ bounds, assigning spinning reserve from remaining ramp-constrained headroom.

This provides a realistic operational benchmark: both approaches satisfy physical grid constraints, isolating the pure economic value of global multi-period MILP optimization.

---

## Visual Analysis & Benchmark Results

### 1. Hourly Dispatch & Spinning Reserve Comparison
Side-by-side comparison of generation stack profiles and hourly spinning reserve coverage between the Feasible Heuristic Baseline and the MILP schedule:

![Hourly Dispatch and Spinning Reserve Comparison](outputs/dispatch_comparison.png)

### 2. Cost Breakdown & Operational Reliability
Comparison of total operating costs (variable, fixed no-load, and start-up components) alongside start-up counts and constraint violation checks:

![Benchmark Cost and Reliability Impact](outputs/benchmark_impact.png)

---

## Monte Carlo Simulation (100 Synthetic Scenarios)

To test performance beyond a single demand curve, `monte_carlo_simulation.py` generates **100 synthetic 24-hour demand profiles** spanning five load regimes (*standard*, *high peak*, *steep morning ramp*, *double peak*, and *high volatility*) with AR(1) autocorrelated noise and random demand spikes:

| Metric | Result |
| :--- | :---: |
| Simulated / Optimal Scenarios | 100 / 100 |
| MILP Strict Win Rate (Lower Total Cost) | 100.0% (100/100) |
| Mean Daily Cost: Baseline vs. MILP | $834,374.59 vs. $824,250.59 |
| Mean Daily Cost Savings (± SD) | $10,124.00 ± $2,973.12 (1.20% ± 0.26%) |
| Median Daily Savings (Min / Max) | $9,900.00 ($3,800.00 / $23,800.00) |
| Mean Start-up Difference (Baseline − MILP) | -0.04 |
| Scenarios with Physical Violations (Baseline / MILP) | 0 / 0 |

![Monte Carlo Simulation Analysis](outputs_monte_carlo/monte_carlo_analysis.png)

### Key Insights
- **Consistent Savings Without Compromising Feasibility:** Both the heuristic baseline and the MILP model achieved **zero constraint violations** across all 100 scenarios, while the MILP outperformed the heuristic in every single run.
- **Strategic Commitment Trade-off:** A mean start-up difference of **-0.04** indicates that the MILP occasionally triggers an additional start-up when doing so unlocks larger fuel and no-load cost reductions over the 24-hour horizon.

---

## Execution

Run the main optimization and benchmark pipeline:

```bash
python main.py
```

Optional CLI flags for `main.py`:

```bash
python main.py --data-dir data --output-dir outputs --reserve-factor 0.10 --lookahead-hours 2
```

Run the standalone Monte Carlo simulation:

```bash
python monte_carlo_simulation.py --n-scenarios 100 --seed 42
```