from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyomo.environ as pyo


def generate_default_generators() -> pd.DataFrame:
    """Create a default thermal generator fleet if no CSV is provided."""
    return pd.DataFrame(
        [
            {
                "generator_id": "G1_Base",
                "p_min": 300.0,
                "p_max": 900.0,
                "var_cost": 25.0,
                "fixed_cost": 1500.0,
                "startup_cost": 10000.0,
                "ramp_up": 500.0,
                "ramp_down": 500.0,
                "min_up": 6,
                "startup_lead_time": 2,
            },
            {
                "generator_id": "G2_CombinedCycle",
                "p_min": 150.0,
                "p_max": 800.0,
                "var_cost": 45.0,
                "fixed_cost": 800.0,
                "startup_cost": 5000.0,
                "ramp_up": 600.0,
                "ramp_down": 600.0,
                "min_up": 3,
                "startup_lead_time": 1,
            },
            {
                "generator_id": "G3_GasTurbine",
                "p_min": 50.0,
                "p_max": 500.0,
                "var_cost": 85.0,
                "fixed_cost": 300.0,
                "startup_cost": 1500.0,
                "ramp_up": 800.0,
                "ramp_down": 800.0,
                "min_up": 1,
                "startup_lead_time": 0,
            },
        ]
    )


def generate_synthetic_demand_scenarios(
    n_scenarios: int,
    base_demand: np.ndarray | None = None,
    seed: int = 42,
    max_feasible_demand: float = 1950.0,
) -> list[pd.DataFrame]:
    """
    Generate diverse synthetic 24-hour demand profiles combining:
    - Daily load regime shifts (mild, high-peak, volatile, double-peak, steep ramp)
    - Autocorrelated hourly noise (AR(1) process)
    - Occasional localized demand spikes
    """
    rng = np.random.default_rng(seed)

    if base_demand is None:
        # Typical 24-hour curve [MW]
        base_demand = np.array(
            [
                620, 580, 560, 550, 570, 630,
                740, 880, 1020, 1120, 1180, 1220,
                1200, 1160, 1140, 1170, 1240, 1340,
                1420, 1460, 1390, 1250, 1050, 820,
            ],
            dtype=float,
        )

    n_hours = len(base_demand)
    hours = np.arange(1, n_hours + 1)
    regimes = ["standard", "high_peak", "steep_morning_ramp", "double_peak", "high_volatility"]

    scenarios: list[pd.DataFrame] = []

    for s in range(n_scenarios):
        regime = regimes[s % len(regimes)]
        scale = rng.uniform(0.88, 1.15)
        curve = base_demand * scale

        if regime == "high_peak":
            evening_bump = np.exp(-0.5 * ((hours - 19.5) / 2.2) ** 2) * rng.uniform(140, 260)
            curve = curve + evening_bump
        elif regime == "steep_morning_ramp":
            morning_ramp = np.exp(-0.5 * ((hours - 9.0) / 1.8) ** 2) * rng.uniform(150, 250)
            night_dip = np.exp(-0.5 * ((hours - 3.5) / 2.0) ** 2) * rng.uniform(60, 120)
            curve = curve + morning_ramp - night_dip
        elif regime == "double_peak":
            noon_peak = np.exp(-0.5 * ((hours - 12.5) / 1.7) ** 2) * rng.uniform(120, 210)
            night_peak = np.exp(-0.5 * ((hours - 20.5) / 1.8) ** 2) * rng.uniform(130, 220)
            curve = curve + noon_peak + night_peak
        elif regime == "high_volatility":
            oscillation = np.sin(hours * rng.uniform(0.7, 1.3)) * rng.uniform(60, 110)
            curve = curve + oscillation

        # AR(1) autocorrelated noise
        sigma = 45.0 if regime == "high_volatility" else 28.0
        phi = 0.65
        noise = np.zeros(n_hours)
        noise[0] = rng.normal(0.0, sigma)
        for h in range(1, n_hours):
            noise[h] = phi * noise[h - 1] + rng.normal(0.0, sigma)

        # Occasional random spike
        if rng.random() < 0.35:
            spike_hour = int(rng.integers(7, 22))
            curve[spike_hour] += rng.uniform(80, 160)

        synthetic_mw = np.clip(curve + noise, 420.0, max_feasible_demand)
        scenarios.append(
            pd.DataFrame(
                {
                    "hour": hours,
                    "demand_mw": np.round(synthetic_mw, 2),
                    "regime": regime,
                }
            )
        )

    return scenarios


def solve_milp_uc(
    df_generators: pd.DataFrame,
    df_demand: pd.DataFrame,
    reserve_factor: float = 0.10,
) -> tuple[bool, pd.DataFrame]:
    """Solve the UCED MILP problem for a single demand scenario using Pyomo + HiGHS."""
    generators = df_generators["generator_id"].tolist()
    hours = df_demand["hour"].tolist()

    gen_params = df_generators.set_index("generator_id")
    p_min = gen_params["p_min"].to_dict()
    p_max = gen_params["p_max"].to_dict()
    var_cost = gen_params["var_cost"].to_dict()
    fixed_cost = gen_params["fixed_cost"].to_dict()
    startup_cost = gen_params["startup_cost"].to_dict()
    ramp_up = gen_params["ramp_up"].to_dict()
    ramp_down = gen_params["ramp_down"].to_dict()
    min_up = gen_params["min_up"].to_dict()
    demand = df_demand.set_index("hour")["demand_mw"].to_dict()

    model = pyo.ConcreteModel(name="UCED_MonteCarlo")
    model.G = pyo.Set(initialize=generators, ordered=True)
    model.T = pyo.Set(initialize=hours, ordered=True)

    model.PMin = pyo.Param(model.G, initialize=p_min)
    model.PMax = pyo.Param(model.G, initialize=p_max)
    model.VarCost = pyo.Param(model.G, initialize=var_cost)
    model.FixedCost = pyo.Param(model.G, initialize=fixed_cost)
    model.StartupCost = pyo.Param(model.G, initialize=startup_cost)
    model.RampUp = pyo.Param(model.G, initialize=ramp_up)
    model.RampDown = pyo.Param(model.G, initialize=ramp_down)
    model.MinUp = pyo.Param(model.G, initialize=min_up)
    model.Demand = pyo.Param(model.T, initialize=demand)

    model.u = pyo.Var(model.G, model.T, within=pyo.Binary)
    model.v = pyo.Var(model.G, model.T, within=pyo.Binary)
    model.p = pyo.Var(model.G, model.T, within=pyo.NonNegativeReals)
    model.r = pyo.Var(model.G, model.T, within=pyo.NonNegativeReals)

    def obj_rule(m: pyo.ConcreteModel):
        return sum(
            m.FixedCost[g] * m.u[g, t]
            + m.VarCost[g] * m.p[g, t]
            + m.StartupCost[g] * m.v[g, t]
            for g in m.G
            for t in m.T
        )

    model.TotalCost = pyo.Objective(rule=obj_rule, sense=pyo.minimize)

    model.PowerBalance = pyo.Constraint(
        model.T, rule=lambda m, t: sum(m.p[g, t] for g in m.G) == m.Demand[t]
    )
    model.SystemReserve = pyo.Constraint(
        model.T, rule=lambda m, t: sum(m.r[g, t] for g in m.G) >= reserve_factor * m.Demand[t]
    )
    model.MaxCap = pyo.Constraint(
        model.G, model.T, rule=lambda m, g, t: m.p[g, t] + m.r[g, t] <= m.PMax[g] * m.u[g, t]
    )
    model.MinCap = pyo.Constraint(
        model.G, model.T, rule=lambda m, g, t: m.PMin[g] * m.u[g, t] <= m.p[g, t]
    )

    def startup_rule(m: pyo.ConcreteModel, g: str, t: int):
        t_list = list(m.T)
        if t == t_list[0]:
            return m.v[g, t] >= m.u[g, t]
        prev_t = t_list[t_list.index(t) - 1]
        return m.v[g, t] >= m.u[g, t] - m.u[g, prev_t]

    model.StartupLogic = pyo.Constraint(model.G, model.T, rule=startup_rule)

    def min_up_rule(m: pyo.ConcreteModel, g: str, t: int):
        ut_g = int(m.MinUp[g])
        t_list = list(m.T)
        idx = t_list.index(t)
        if idx + ut_g <= len(t_list):
            return sum(m.u[g, t_list[k]] for k in range(idx, idx + ut_g)) >= ut_g * m.v[g, t]
        return pyo.Constraint.Skip

    model.MinUpConstraint = pyo.Constraint(model.G, model.T, rule=min_up_rule)

    def ramp_up_rule(m: pyo.ConcreteModel, g: str, t: int):
        t_list = list(m.T)
        if t == t_list[0]:
            return pyo.Constraint.Skip
        prev_t = t_list[t_list.index(t) - 1]
        return (m.p[g, t] + m.r[g, t]) - m.p[g, prev_t] <= m.RampUp[g]

    model.RampUpConstraint = pyo.Constraint(model.G, model.T, rule=ramp_up_rule)

    def ramp_down_rule(m: pyo.ConcreteModel, g: str, t: int):
        t_list = list(m.T)
        if t == t_list[0]:
            return pyo.Constraint.Skip
        prev_t = t_list[t_list.index(t) - 1]
        return m.p[g, prev_t] - m.p[g, t] <= m.RampDown[g]

    model.RampDownConstraint = pyo.Constraint(model.G, model.T, rule=ramp_down_rule)

    solver = pyo.SolverFactory("appsi_highs")
    results = solver.solve(model, tee=False)

    if results.solver.termination_condition != pyo.TerminationCondition.optimal:
        return False, pd.DataFrame()

    rows = []
    for t in hours:
        for g in generators:
            rows.append(
                {
                    "hour": t,
                    "generator_id": g,
                    "status": int(round(pyo.value(model.u[g, t]))),
                    "power_mw": float(pyo.value(model.p[g, t])),
                    "reserve_mw": float(pyo.value(model.r[g, t])),
                }
            )
    return True, pd.DataFrame(rows)


def run_feasible_baseline(
    df_generators: pd.DataFrame,
    df_demand: pd.DataFrame,
    reserve_factor: float = 0.10,
    lookahead_hours: int = 2,
) -> pd.DataFrame:
    """
    Feasible heuristic baseline accounting for start-up lead times, minimum up-times,
    ramp rates, and spinning reserve requirements.
    """
    gens = df_generators.set_index("generator_id")
    hours = df_demand["hour"].tolist()
    n_hours = len(hours)
    demand_values = df_demand["demand_mw"].astype(float).tolist()
    generator_ids = df_generators["generator_id"].tolist()

    ordered_gens = gens.sort_values("var_cost").index.tolist()
    has_lead_time = "startup_lead_time" in gens.columns
    lead_time = {
        g: max(0, int(gens.loc[g, "startup_lead_time"])) if has_lead_time else 0
        for g in generator_ids
    }
    min_up_hours = {g: max(1, int(gens.loc[g, "min_up"])) for g in generator_ids}

    remaining_min_up = {g: 0 for g in generator_ids}
    prev_status = {g: 0 for g in generator_ids}
    prev_power = {g: 0.0 for g in generator_ids}

    rows: list[dict[str, float | int | str]] = []

    for idx, hour in enumerate(hours):
        demand_t = demand_values[idx]
        required_reserve_t = reserve_factor * demand_t

        horizon_end = min(n_hours, idx + 1 + lookahead_hours)
        peak_future_demand = max(demand_values[idx:horizon_end])
        target_capacity = max(
            demand_t + required_reserve_t,
            peak_future_demand * (1.0 + reserve_factor),
        )

        active: list[str] = [g for g in ordered_gens if remaining_min_up[g] > 0]

        for g in ordered_gens:
            if g in active:
                continue
            lt = lead_time[g]
            if lt > 0 and idx + lt < n_hours:
                future_demand = demand_values[idx + lt]
                current_max = sum(float(gens.loc[u_g, "p_max"]) for u_g in active)
                if current_max < future_demand * (1.0 + reserve_factor):
                    active.append(g)

        committed_max = sum(float(gens.loc[g, "p_max"]) for g in active)
        for g in ordered_gens:
            if g in active:
                continue
            if committed_max < target_capacity or len(active) == 0:
                active.append(g)
                committed_max += float(gens.loc[g, "p_max"])

        while (
            len(active) > 1
            and sum(float(gens.loc[g, "p_min"]) for g in active) > demand_t
        ):
            droppable = next(
                (g for g in reversed(active) if remaining_min_up[g] == 0), None
            )
            if droppable is None:
                break
            active.remove(droppable)

        p_low: dict[str, float] = {}
        p_high: dict[str, float] = {}
        for g in generator_ids:
            if g in active:
                pmin_g = float(gens.loc[g, "p_min"])
                pmax_g = float(gens.loc[g, "p_max"])
                ru_g = float(gens.loc[g, "ramp_up"])
                rd_g = float(gens.loc[g, "ramp_down"])

                if idx == 0 or prev_status[g] == 0:
                    low_val = min(pmin_g, ru_g) if idx > 0 else pmin_g
                    high_val = min(pmax_g, ru_g) if idx > 0 else pmax_g
                else:
                    low_val = max(pmin_g, prev_power[g] - rd_g)
                    high_val = min(pmax_g, prev_power[g] + ru_g)

                if low_val > high_val:
                    low_val = high_val
                p_low[g] = low_val
                p_high[g] = high_val
            else:
                p_low[g] = 0.0
                p_high[g] = 0.0

        power_alloc = {g: p_low[g] for g in generator_ids}
        remaining_demand = demand_t - sum(power_alloc.values())

        for g in ordered_gens:
            if g not in active:
                continue
            headroom = max(0.0, p_high[g] - power_alloc[g])
            added = min(headroom, max(0.0, remaining_demand))
            power_alloc[g] += added
            remaining_demand -= added

        if remaining_demand > 1e-6:
            for g in ordered_gens:
                if g not in active:
                    continue
                pmax_g = float(gens.loc[g, "p_max"])
                extra = max(0.0, pmax_g - power_alloc[g])
                taken = min(extra, remaining_demand)
                power_alloc[g] += taken
                remaining_demand -= taken
                if remaining_demand <= 1e-6:
                    break

        reserve_alloc = {g: 0.0 for g in generator_ids}
        remaining_reserve = required_reserve_t
        for g in ordered_gens:
            if g not in active:
                continue
            pmax_g = float(gens.loc[g, "p_max"])
            ru_g = float(gens.loc[g, "ramp_up"])
            cap_room = max(0.0, pmax_g - power_alloc[g])
            ramp_room = (
                max(0.0, (prev_power[g] + ru_g) - power_alloc[g]) if idx > 0 else cap_room
            )
            max_res_g = min(cap_room, ramp_room)
            assigned = min(max_res_g, remaining_reserve)
            reserve_alloc[g] = assigned
            remaining_reserve -= assigned

        for g in generator_ids:
            status_t = 1 if g in active else 0
            started = 1 if (status_t == 1 and prev_status[g] == 0) else 0

            if started == 1:
                remaining_min_up[g] = max(0, min_up_hours[g] - 1)
            elif status_t == 1:
                remaining_min_up[g] = max(0, remaining_min_up[g] - 1)
            else:
                remaining_min_up[g] = 0

            prev_status[g] = status_t
            prev_power[g] = power_alloc[g]

            rows.append(
                {
                    "hour": hour,
                    "generator_id": g,
                    "status": status_t,
                    "power_mw": power_alloc[g],
                    "reserve_mw": reserve_alloc[g],
                }
            )

    return pd.DataFrame(rows)


def audit_schedule(
    df_schedule: pd.DataFrame,
    df_generators: pd.DataFrame,
    df_demand: pd.DataFrame,
    reserve_factor: float = 0.10,
) -> dict[str, float | int]:
    """Compute operating cost components, start-up count, and constraint violations."""
    gens = df_generators.set_index("generator_id")
    hours = df_demand["hour"].tolist()
    demand_map = df_demand.set_index("hour")["demand_mw"].to_dict()
    generator_ids = df_generators["generator_id"].tolist()

    status_piv = df_schedule.pivot(
        index="hour", columns="generator_id", values="status"
    ).reindex(index=hours, columns=generator_ids, fill_value=0)
    power_piv = df_schedule.pivot(
        index="hour", columns="generator_id", values="power_mw"
    ).reindex(index=hours, columns=generator_ids, fill_value=0.0)
    reserve_piv = df_schedule.pivot(
        index="hour", columns="generator_id", values="reserve_mw"
    ).reindex(index=hours, columns=generator_ids, fill_value=0.0)

    var_cost = 0.0
    fixed_cost = 0.0
    startup_cost = 0.0
    startups = 0
    ramp_violations = 0
    min_up_violations = 0
    reserve_shortfall_hours = 0
    tol = 1e-4

    for hour in hours:
        req_res = reserve_factor * float(demand_map[hour])
        if float(reserve_piv.loc[hour].sum()) + tol < req_res:
            reserve_shortfall_hours += 1

    for idx, hour in enumerate(hours):
        for g in generator_ids:
            u_t = int(round(float(status_piv.loc[hour, g])))
            p_t = float(power_piv.loc[hour, g])

            if idx == 0:
                is_startup = 1 if u_t == 1 else 0
            else:
                prev_h = hours[idx - 1]
                u_prev = int(round(float(status_piv.loc[prev_h, g])))
                p_prev = float(power_piv.loc[prev_h, g])
                is_startup = 1 if (u_t == 1 and u_prev == 0) else 0

                dp = p_t - p_prev
                if dp > float(gens.loc[g, "ramp_up"]) + tol or -dp > float(
                    gens.loc[g, "ramp_down"]
                ) + tol:
                    ramp_violations += 1

            startups += is_startup
            var_cost += float(gens.loc[g, "var_cost"]) * p_t
            fixed_cost += float(gens.loc[g, "fixed_cost"]) * u_t
            startup_cost += float(gens.loc[g, "startup_cost"]) * is_startup

            if is_startup == 1:
                ut_g = int(gens.loc[g, "min_up"])
                if idx + ut_g <= len(hours):
                    win_sum = sum(
                        int(round(float(status_piv.loc[hours[k], g])))
                        for k in range(idx, idx + ut_g)
                    )
                    if win_sum < ut_g:
                        min_up_violations += 1

    total_cost = var_cost + fixed_cost + startup_cost
    total_violations = ramp_violations + min_up_violations + reserve_shortfall_hours

    return {
        "total_cost": total_cost,
        "variable_cost": var_cost,
        "fixed_cost": fixed_cost,
        "startup_cost": startup_cost,
        "startups": startups,
        "ramp_violations": ramp_violations,
        "min_up_violations": min_up_violations,
        "reserve_shortfall_hours": reserve_shortfall_hours,
        "total_violations": total_violations,
    }


def summarize_monte_carlo(df_runs: pd.DataFrame) -> pd.DataFrame:
    """Compute aggregate statistical summary across all feasible Monte Carlo scenarios."""
    valid = df_runs[df_runs["milp_optimal"]].copy()
    if valid.empty:
        raise RuntimeError("No optimal MILP solutions were found across the simulated scenarios.")

    n_valid = len(valid)
    milp_strict_wins = int((valid["cost_savings"] > 1e-2).sum())
    milp_ties = int((np.abs(valid["cost_savings"]) <= 1e-2).sum())
    milp_win_or_tie = int((valid["cost_savings"] >= -1e-2).sum())
    baseline_violations_count = int((valid["base_total_violations"] > 0).sum())
    milp_violations_count = int((valid["milp_total_violations"] > 0).sum())

    summary_rows = [
        {"metric": "Total Simulated Scenarios", "value": int(len(df_runs))},
        {"metric": "Valid Optimal Scenarios", "value": n_valid},
        {"metric": "MILP Strict Wins (Lower Cost)", "value": milp_strict_wins},
        {"metric": "MILP Ties (Equal Cost)", "value": milp_ties},
        {
            "metric": "MILP Win + Tie Rate (%)",
            "value": round(100.0 * milp_win_or_tie / n_valid, 2),
        },
        {
            "metric": "MILP Strict Win Rate (%)",
            "value": round(100.0 * milp_strict_wins / n_valid, 2),
        },
        {
            "metric": "Mean Baseline Total Cost ($)",
            "value": round(float(valid["base_total_cost"].mean()), 2),
        },
        {
            "metric": "Mean MILP Total Cost ($)",
            "value": round(float(valid["milp_total_cost"].mean()), 2),
        },
        {
            "metric": "Mean Cost Savings ($)",
            "value": round(float(valid["cost_savings"].mean()), 2),
        },
        {
            "metric": "Std Dev Cost Savings ($)",
            "value": round(float(valid["cost_savings"].std(ddof=1)), 2) if n_valid > 1 else 0.0,
        },
        {
            "metric": "Median Cost Savings ($)",
            "value": round(float(valid["cost_savings"].median()), 2),
        },
        {
            "metric": "Min / Max Cost Savings ($)",
            "value": f"{valid['cost_savings'].min():,.2f} / {valid['cost_savings'].max():,.2f}",
        },
        {
            "metric": "Mean Cost Savings (%)",
            "value": round(float(valid["cost_savings_pct"].mean()), 2),
        },
        {
            "metric": "Std Dev Cost Savings (%)",
            "value": round(float(valid["cost_savings_pct"].std(ddof=1)), 2) if n_valid > 1 else 0.0,
        },
        {
            "metric": "Mean Start-up Reduction (Baseline - MILP)",
            "value": round(float(valid["startup_reduction"].mean()), 2),
        },
        {
            "metric": "Scenarios with Baseline Violations",
            "value": baseline_violations_count,
        },
        {
            "metric": "Scenarios with MILP Violations",
            "value": milp_violations_count,
        },
    ]
    return pd.DataFrame(summary_rows)


def plot_monte_carlo_results(
    scenarios: list[pd.DataFrame],
    df_runs: pd.DataFrame,
    output_path: Path,
) -> None:
    """Create a 3-panel summary figure of synthetic demand patterns and savings distribution."""
    valid = df_runs[df_runs["milp_optimal"]].copy()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # Panel 1: Sample synthetic demand profiles
    ax0 = axes[0]
    sample_count = min(20, len(scenarios))
    for i in range(sample_count):
        ax0.plot(
            scenarios[i]["hour"],
            scenarios[i]["demand_mw"],
            alpha=0.35,
            lw=1.3,
        )
    all_curves = np.array([sc["demand_mw"].values for sc in scenarios])
    ax0.plot(
        scenarios[0]["hour"],
        all_curves.mean(axis=0),
        color="black",
        lw=2.4,
        ls="--",
        label="Mean Demand Profile",
    )
    ax0.set_title(f"Synthetic Demand Scenarios (n={len(scenarios)})", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Hour of Day")
    ax0.set_ylabel("Demand (MW)")
    ax0.grid(True, linestyle=":", alpha=0.5)
    ax0.legend(loc="upper left", fontsize=9)

    # Panel 2: Distribution of MILP cost savings ($)
    ax1 = axes[1]
    savings_k = valid["cost_savings"].values / 1000.0
    mean_s = savings_k.mean()
    std_s = savings_k.std(ddof=1) if len(savings_k) > 1 else 0.0

    ax1.hist(savings_k, bins=min(20, max(6, len(savings_k) // 3)), color="#2b5c8f", edgecolor="white", alpha=0.88)
    ax1.axvline(mean_s, color="#d62828", lw=2.2, ls="--", label=f"Mean: ${mean_s:,.2f}k")
    ax1.axvspan(mean_s - std_s, mean_s + std_s, color="#d62828", alpha=0.14, label=f"±1 SD: ${std_s:,.2f}k")
    ax1.set_title("MILP Cost Savings Distribution", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Cost Savings vs. Baseline ($ Thousands)")
    ax1.set_ylabel("Scenario Frequency")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9)

    # Panel 3: Savings by demand regime
    ax2 = axes[2]
    regime_stats = (
        valid.groupby("regime")["cost_savings_pct"]
        .agg(["mean", "std"])
        .fillna(0.0)
        .sort_values("mean", ascending=True)
    )
    y_pos = np.arange(len(regime_stats))
    ax2.barh(
        y_pos,
        regime_stats["mean"].values,
        xerr=regime_stats["std"].values,
        color="#1d6f42",
        alpha=0.88,
        capsize=4,
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(regime_stats.index.tolist(), fontsize=9.5)
    ax2.set_xlabel("Mean Cost Savings (%) ± 1 SD")
    ax2.set_title("Savings by Load Regime", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    fig.suptitle(
        "Monte Carlo Simulation: MILP vs. Feasible Heuristic Baseline",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone Monte Carlo simulation comparing MILP UCED against a feasible baseline."
    )
    parser.add_argument(
        "--n-scenarios",
        type=int,
        default=50,
        help="Number of synthetic 24-hour demand scenarios to simulate (default: 50).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--generators-csv",
        type=Path,
        default=None,
        help="Optional path to generators.csv. Uses built-in fleet parameters if omitted.",
    )
    parser.add_argument(
        "--base-demand-csv",
        type=Path,
        default=None,
        help="Optional path to base demand_profile.csv to perturb across scenarios.",
    )
    parser.add_argument(
        "--reserve-factor",
        type=float,
        default=0.10,
        help="Spinning reserve requirement as a fraction of demand (default: 0.10).",
    )
    parser.add_argument(
        "--lookahead-hours",
        type=int,
        default=2,
        help="Look-ahead window in hours for the feasible heuristic baseline (default: 2).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs_monte_carlo"),
        help="Directory where Monte Carlo CSV reports and plots will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.generators_csv is not None and args.generators_csv.exists():
        df_generators = pd.read_csv(args.generators_csv)
        df_generators.columns = df_generators.columns.str.strip()
    else:
        df_generators = generate_default_generators()

    base_demand_arr = None
    if args.base_demand_csv is not None and args.base_demand_csv.exists():
        df_base_dem = pd.read_csv(args.base_demand_csv)
        df_base_dem.columns = df_base_dem.columns.str.strip()
        base_demand_arr = df_base_dem["demand_mw"].astype(float).values

    # Keep synthetic peak within feasible fleet capacity minus spinning reserve
    total_fleet_max = float(df_generators["p_max"].sum())
    max_feasible_demand = (total_fleet_max / (1.0 + args.reserve_factor)) * 0.96

    print(f"=== MONTE CARLO UCED SIMULATION ({args.n_scenarios} SCENARIOS) ===")
    scenarios = generate_synthetic_demand_scenarios(
        n_scenarios=args.n_scenarios,
        base_demand=base_demand_arr,
        seed=args.seed,
        max_feasible_demand=max_feasible_demand,
    )

    records: list[dict[str, float | int | str | bool]] = []

    for idx, df_dem in enumerate(scenarios, start=1):
        regime = str(df_dem["regime"].iloc[0])
        peak_mw = float(df_dem["demand_mw"].max())
        total_mwh = float(df_dem["demand_mw"].sum())

        is_opt, df_milp = solve_milp_uc(
            df_generators, df_dem[["hour", "demand_mw"]], reserve_factor=args.reserve_factor
        )
        df_base = run_feasible_baseline(
            df_generators,
            df_dem[["hour", "demand_mw"]],
            reserve_factor=args.reserve_factor,
            lookahead_hours=args.lookahead_hours,
        )

        base_audit = audit_schedule(
            df_base, df_generators, df_dem[["hour", "demand_mw"]], reserve_factor=args.reserve_factor
        )

        if is_opt:
            milp_audit = audit_schedule(
                df_milp,
                df_generators,
                df_dem[["hour", "demand_mw"]],
                reserve_factor=args.reserve_factor,
            )
            savings = float(base_audit["total_cost"]) - float(milp_audit["total_cost"])
            savings_pct = (
                (savings / float(base_audit["total_cost"])) * 100.0
                if float(base_audit["total_cost"]) > 0
                else 0.0
            )
            startup_red = int(base_audit["startups"]) - int(milp_audit["startups"])
        else:
            milp_audit = {k: np.nan for k in base_audit}
            savings = np.nan
            savings_pct = np.nan
            startup_red = np.nan

        records.append(
            {
                "scenario_id": idx,
                "regime": regime,
                "peak_demand_mw": round(peak_mw, 2),
                "total_energy_mwh": round(total_mwh, 2),
                "milp_optimal": is_opt,
                "base_total_cost": round(float(base_audit["total_cost"]), 2),
                "milp_total_cost": round(float(milp_audit["total_cost"]), 2) if is_opt else np.nan,
                "cost_savings": round(float(savings), 2) if is_opt else np.nan,
                "cost_savings_pct": round(float(savings_pct), 2) if is_opt else np.nan,
                "base_startups": int(base_audit["startups"]),
                "milp_startups": int(milp_audit["startups"]) if is_opt else np.nan,
                "startup_reduction": startup_red,
                "base_total_violations": int(base_audit["total_violations"]),
                "milp_total_violations": int(milp_audit["total_violations"]) if is_opt else np.nan,
            }
        )

        if idx % 10 == 0 or idx == args.n_scenarios:
            print(f"  Completed {idx}/{args.n_scenarios} scenarios...")

    df_runs = pd.DataFrame(records)
    df_summary = summarize_monte_carlo(df_runs)

    runs_csv = output_dir / "monte_carlo_scenarios.csv"
    summary_csv = output_dir / "monte_carlo_summary.csv"
    plot_png = output_dir / "monte_carlo_analysis.png"

    df_runs.to_csv(runs_csv, index=False)
    df_summary.to_csv(summary_csv, index=False)
    plot_monte_carlo_results(scenarios, df_runs, plot_png)

    print("=== MONTE CARLO SUMMARY ===")
    print(df_summary.to_string(index=False))
    print(f"-> Scenario-level results saved to: {runs_csv}")
    print(f"-> Statistical summary saved to:     {summary_csv}")
    print(f"-> Summary visualization saved to:    {plot_png}")


if __name__ == "__main__":
    main()
