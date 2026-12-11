from __future__ import annotations

from pathlib import Path
import pandas as pd


def wide_to_long_schedule(df_wide: pd.DataFrame, generator_ids: list[str]) -> pd.DataFrame:
    """Convert wide MILP output into long schedule format ['hour', 'generator_id', 'status', 'power_mw', 'reserve_mw']."""
    rows: list[dict[str, float | int | str]] = []
    for _, record in df_wide.iterrows():
        hour = int(record["hour"])
        for gen_id in generator_ids:
            rows.append(
                {
                    "hour": hour,
                    "generator_id": gen_id,
                    "status": int(round(float(record[f"status_{gen_id}"]))),
                    "power_mw": float(record[f"power_{gen_id}"]),
                    "reserve_mw": float(record[f"reserve_{gen_id}"]),
                }
            )
    return pd.DataFrame(rows)


def run_feasible_baseline(
    df_generators: pd.DataFrame,
    df_demand: pd.DataFrame,
    reserve_factor: float = 0.10,
    lookahead_hours: int = 2,
) -> pd.DataFrame:
    """
    Feasible heuristic baseline that respects start-up lead times, minimum up-times,
    ramp limits, and spinning reserve requirements.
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

        # 1. Keep units locked by minimum up-time
        active: list[str] = [g for g in ordered_gens if remaining_min_up[g] > 0]

        # 2. Pre-commit units ahead of demand ramps based on start-up lead time
        for g in ordered_gens:
            if g in active:
                continue
            lt = lead_time[g]
            if lt > 0 and idx + lt < n_hours:
                future_demand = demand_values[idx + lt]
                current_max = sum(float(gens.loc[u_g, "p_max"]) for u_g in active)
                if current_max < future_demand * (1.0 + reserve_factor):
                    active.append(g)

        # 3. Commit additional units by ascending variable cost
        committed_max = sum(float(gens.loc[g, "p_max"]) for g in active)
        for g in ordered_gens:
            if g in active:
                continue
            if committed_max < target_capacity or len(active) == 0:
                active.append(g)
                committed_max += float(gens.loc[g, "p_max"])

        # Avoid excess minimum generation above demand when units can be turned off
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

        # 4. Compute ramp-feasible and technical power bounds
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

        # 5. Dispatch active power in merit order within feasible bounds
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

        # 6. Allocate spinning reserve within remaining capacity and ramp headroom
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

        # 7. Update state and minimum up-time counters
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


def evaluate_schedule_metrics(
    model_name: str,
    df_schedule: pd.DataFrame,
    df_generators: pd.DataFrame,
    df_demand: pd.DataFrame,
    reserve_factor: float = 0.10,
) -> dict[str, float | int | str]:
    """Compute operating costs, start-up counts, and constraint violations for a schedule."""
    gens = df_generators.set_index("generator_id")
    hours = df_demand["hour"].tolist()
    demand_map = df_demand.set_index("hour")["demand_mw"].to_dict()
    generator_ids = df_generators["generator_id"].tolist()

    status_pivot = df_schedule.pivot(
        index="hour", columns="generator_id", values="status"
    ).reindex(index=hours, columns=generator_ids, fill_value=0)
    power_pivot = df_schedule.pivot(
        index="hour", columns="generator_id", values="power_mw"
    ).reindex(index=hours, columns=generator_ids, fill_value=0.0)
    reserve_pivot = df_schedule.pivot(
        index="hour", columns="generator_id", values="reserve_mw"
    ).reindex(index=hours, columns=generator_ids, fill_value=0.0)

    variable_cost = 0.0
    fixed_cost = 0.0
    startup_cost = 0.0
    total_startups = 0
    ramp_violations = 0
    min_up_violations = 0
    reserve_shortfall_hours = 0
    tol = 1e-5

    for hour in hours:
        req_reserve = reserve_factor * float(demand_map[hour])
        if float(reserve_pivot.loc[hour].sum()) + tol < req_reserve:
            reserve_shortfall_hours += 1

    for idx, hour in enumerate(hours):
        for g in generator_ids:
            u_t = int(round(float(status_pivot.loc[hour, g])))
            p_t = float(power_pivot.loc[hour, g])

            if idx == 0:
                is_startup = 1 if u_t == 1 else 0
            else:
                prev_hour = hours[idx - 1]
                u_prev = int(round(float(status_pivot.loc[prev_hour, g])))
                p_prev = float(power_pivot.loc[prev_hour, g])
                is_startup = 1 if (u_t == 1 and u_prev == 0) else 0

                delta_p = p_t - p_prev
                if delta_p > float(gens.loc[g, "ramp_up"]) + tol or -delta_p > float(
                    gens.loc[g, "ramp_down"]
                ) + tol:
                    ramp_violations += 1

            total_startups += is_startup
            variable_cost += float(gens.loc[g, "var_cost"]) * p_t
            fixed_cost += float(gens.loc[g, "fixed_cost"]) * u_t
            startup_cost += float(gens.loc[g, "startup_cost"]) * is_startup

            if is_startup == 1:
                min_up_g = int(gens.loc[g, "min_up"])
                if idx + min_up_g <= len(hours):
                    active_window = sum(
                        int(round(float(status_pivot.loc[hours[k], g])))
                        for k in range(idx, idx + min_up_g)
                    )
                    if active_window < min_up_g:
                        min_up_violations += 1

    total_cost = variable_cost + fixed_cost + startup_cost

    return {
        "model": model_name,
        "total_cost": round(total_cost, 2),
        "variable_cost": round(variable_cost, 2),
        "fixed_cost": round(fixed_cost, 2),
        "startup_cost": round(startup_cost, 2),
        "total_startups": total_startups,
        "reserve_shortfall_hours": reserve_shortfall_hours,
        "ramp_violations": ramp_violations,
        "min_up_violations": min_up_violations,
    }


def build_comparison_table(
    df_results_mip: pd.DataFrame,
    df_generators: pd.DataFrame,
    df_demand: pd.DataFrame,
    output_csv: Path,
    reserve_factor: float = 0.10,
    lookahead_hours: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the feasible heuristic baseline, audit both schedules, and save CSV summary."""
    generator_ids = df_generators["generator_id"].tolist()
    df_baseline_long = run_feasible_baseline(
        df_generators,
        df_demand,
        reserve_factor=reserve_factor,
        lookahead_hours=lookahead_hours,
    )
    df_mip_long = wide_to_long_schedule(df_results_mip, generator_ids)

    baseline_metrics = evaluate_schedule_metrics(
        "Feasible Heuristic Baseline",
        df_baseline_long,
        df_generators,
        df_demand,
        reserve_factor=reserve_factor,
    )
    mip_metrics = evaluate_schedule_metrics(
        "MILP (Pyomo + HiGHS)",
        df_mip_long,
        df_generators,
        df_demand,
        reserve_factor=reserve_factor,
    )

    savings = float(baseline_metrics["total_cost"]) - float(mip_metrics["total_cost"])
    savings_pct = (
        (savings / float(baseline_metrics["total_cost"])) * 100.0
        if float(baseline_metrics["total_cost"]) > 0
        else 0.0
    )

    baseline_metrics["cost_savings"] = 0.0
    baseline_metrics["cost_savings_pct"] = 0.0
    mip_metrics["cost_savings"] = round(savings, 2)
    mip_metrics["cost_savings_pct"] = round(savings_pct, 2)

    comparison_df = pd.DataFrame([baseline_metrics, mip_metrics])
    comparison_df.to_csv(output_csv, index=False)
    return comparison_df, df_baseline_long