from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _long_to_wide_schedule(
    df_long: pd.DataFrame, df_demand: pd.DataFrame
) -> pd.DataFrame:
    """Convert long schedule format into wide format aligned with MILP output."""
    hours = df_demand["hour"].tolist()
    demand_map = df_demand.set_index("hour")["demand_mw"].to_dict()

    power_piv = (
        df_long.pivot(index="hour", columns="generator_id", values="power_mw")
        .reindex(hours)
        .fillna(0.0)
    )
    reserve_piv = (
        df_long.pivot(index="hour", columns="generator_id", values="reserve_mw")
        .reindex(hours)
        .fillna(0.0)
    )
    status_piv = (
        df_long.pivot(index="hour", columns="generator_id", values="status")
        .reindex(hours)
        .fillna(0)
    )

    wide = pd.DataFrame({"hour": hours, "demand": [demand_map[h] for h in hours]})
    for gen_id in power_piv.columns:
        wide[f"power_{gen_id}"] = power_piv[gen_id].values
        wide[f"reserve_{gen_id}"] = reserve_piv[gen_id].values
        wide[f"status_{gen_id}"] = status_piv[gen_id].values
    return wide


def plot_dispatch_comparison(
    df_results_mip: pd.DataFrame,
    df_baseline_long: pd.DataFrame,
    df_demand: pd.DataFrame,
    output_dir: str | Path = "outputs",
    reserve_factor: float = 0.10,
) -> None:
    """Plot side-by-side hourly dispatch schedules and spinning reserve coverage."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df_baseline_wide = _long_to_wide_schedule(df_baseline_long, df_demand)

    hours = df_results_mip["hour"].values
    demand = df_results_mip["demand"].values
    required_reserve = reserve_factor * demand

    power_cols = [c for c in df_results_mip.columns if c.startswith("power_")]
    gen_labels = [c.replace("power_", "") for c in power_cols]
    colors = ["#2b5c8f", "#3891a6", "#f28f3b", "#6a994e"]

    fig = plt.figure(figsize=(15, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.35, wspace=0.18)

    ax_base = fig.add_subplot(grid[0, 0])
    ax_mip = fig.add_subplot(grid[0, 1], sharey=ax_base)
    ax_reserve = fig.add_subplot(grid[1, :])

    ax_base.stackplot(
        hours,
        [df_baseline_wide[c].values for c in power_cols],
        labels=gen_labels,
        colors=colors[: len(power_cols)],
        alpha=0.88,
    )
    ax_base.plot(hours, demand, color="black", lw=2.2, ls="--", label="Demand")
    ax_base.set_title("Feasible Heuristic Baseline", fontsize=12, fontweight="bold")
    ax_base.set_xlabel("Hour")
    ax_base.set_ylabel("Power Output (MW)")
    ax_base.grid(True, linestyle=":", alpha=0.5)
    ax_base.legend(loc="upper left", fontsize=9, frameon=True)

    ax_mip.stackplot(
        hours,
        [df_results_mip[c].values for c in power_cols],
        labels=gen_labels,
        colors=colors[: len(power_cols)],
        alpha=0.88,
    )
    ax_mip.plot(hours, demand, color="black", lw=2.2, ls="--", label="Demand")
    ax_mip.set_title("MILP Optimization (Pyomo + HiGHS)", fontsize=12, fontweight="bold")
    ax_mip.set_xlabel("Hour")
    ax_mip.grid(True, linestyle=":", alpha=0.5)
    ax_mip.legend(loc="upper left", fontsize=9, frameon=True)

    reserve_cols = [c for c in df_results_mip.columns if c.startswith("reserve_")]
    baseline_reserve_total = df_baseline_wide[reserve_cols].sum(axis=1).values
    mip_reserve_total = df_results_mip[reserve_cols].sum(axis=1).values

    ax_reserve.plot(
        hours,
        required_reserve,
        color="#d62828",
        lw=2.3,
        ls="--",
        label=f"Required Reserve ({int(reserve_factor * 100)}% Demand)",
    )
    ax_reserve.plot(
        hours,
        baseline_reserve_total,
        color="#7f8c8d",
        lw=2.0,
        marker="o",
        markersize=4,
        label="Reserve - Feasible Baseline",
    )
    ax_reserve.plot(
        hours,
        mip_reserve_total,
        color="#1d6f42",
        lw=2.2,
        marker="s",
        markersize=4,
        label="Reserve - MILP",
    )
    ax_reserve.set_title("Hourly Spinning Reserve Coverage", fontsize=12, fontweight="bold")
    ax_reserve.set_xlabel("Hour")
    ax_reserve.set_ylabel("Spinning Reserve (MW)")
    ax_reserve.grid(True, linestyle=":", alpha=0.5)
    ax_reserve.legend(loc="upper left", fontsize=9, frameon=True)

    fig.suptitle(
        "Dispatch & Spinning Reserve Comparison: Feasible Baseline vs. MILP",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    output_file = out_path / "dispatch_comparison.png"
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"-> Dispatch comparison plot saved to: {output_file}")


def plot_benchmark_impact(
    df_summary: pd.DataFrame,
    output_dir: str | Path = "outputs",
) -> None:
    """Plot operating cost breakdown and reliability metrics across models."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    models = df_summary["model"].tolist()
    x = np.arange(len(models))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    var_cost = df_summary["variable_cost"].values / 1000.0
    fixed_cost = df_summary["fixed_cost"].values / 1000.0
    startup_cost = df_summary["startup_cost"].values / 1000.0
    totals = df_summary["total_cost"].values / 1000.0

    width = 0.45
    ax1.bar(x, var_cost, width, label="Variable Cost", color="#2b5c8f")
    ax1.bar(x, fixed_cost, width, bottom=var_cost, label="Fixed Cost", color="#3891a6")
    ax1.bar(
        x,
        startup_cost,
        width,
        bottom=var_cost + fixed_cost,
        label="Start-up Cost",
        color="#f28f3b",
    )

    for idx, total in enumerate(totals):
        ax1.text(
            x[idx],
            total + max(totals) * 0.015,
            f"${total:,.1f}k",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Cost ($ Thousands)")
    ax1.set_ylim(0, max(totals) * 1.15)
    ax1.set_title("Operating Cost Breakdown", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9)

    metrics = [
        ("total_startups", "Start-ups"),
        ("reserve_shortfall_hours", "Reserve Shortfall (h)"),
        ("ramp_violations", "Ramp Violations"),
        ("min_up_violations", "Min-Up Violations"),
    ]
    bar_width = 0.34
    mx = np.arange(len(metrics))

    base_vals = [df_summary.iloc[0][col] for col, _ in metrics]
    mip_vals = [df_summary.iloc[1][col] for col, _ in metrics]

    rects_base = ax2.bar(
        mx - bar_width / 2, base_vals, bar_width, label=models[0], color="#8d99ae"
    )
    rects_mip = ax2.bar(
        mx + bar_width / 2, mip_vals, bar_width, label=models[1], color="#1d6f42"
    )

    for rect in list(rects_base) + list(rects_mip):
        height = rect.get_height()
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            height + 0.15,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax2.set_xticks(mx)
    ax2.set_xticklabels([label for _, label in metrics], fontsize=9.5)
    ax2.set_ylabel("Count / Hours")
    ax2.set_ylim(0, max(max(base_vals), max(mip_vals), 1) * 1.25)
    ax2.set_title("Start-ups & Constraint Violations", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=9)

    fig.suptitle(
        "Benchmark Summary: Operating Cost & Operational Feasibility",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    output_file = out_path / "benchmark_impact.png"
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"-> Benchmark impact plot saved to: {output_file}")