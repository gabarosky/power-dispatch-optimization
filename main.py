from __future__ import annotations

import argparse
from pathlib import Path

from src.benchmark import build_comparison_table
from src.data_loader import load_data
from src.model import solve_ucp
from src.visualization import plot_benchmark_impact, plot_dispatch_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unit Commitment and Economic Dispatch (UCED) MILP optimization pipeline."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing input CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where output CSV files and plots are saved.",
    )
    parser.add_argument(
        "--reserve-factor",
        type=float,
        default=0.10,
        help="Required spinning reserve as a fraction of hourly demand.",
    )
    parser.add_argument(
        "--lookahead-hours",
        type=int,
        default=2,
        help="Look-ahead window in hours for the feasible heuristic baseline.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== STARTING UCED MILP OPTIMIZATION PIPELINE ===")

    print("[1/5] Loading input data...")
    df_generators, df_demand = load_data(args.data_dir)

    print("[2/5] Solving MILP model with Pyomo and HiGHS...")
    df_results = solve_ucp(
        df_generators,
        df_demand,
        reserve_factor=args.reserve_factor,
    )

    print("[3/5] Evaluating feasible baseline and exporting comparison summary...")
    summary_path = output_dir / "comparison_summary.csv"
    df_summary, df_baseline_long = build_comparison_table(
        df_results_mip=df_results,
        df_generators=df_generators,
        df_demand=df_demand,
        output_csv=summary_path,
        reserve_factor=args.reserve_factor,
        lookahead_hours=args.lookahead_hours,
    )
    print(f"-> Comparison summary saved to: {summary_path}")
    print(df_summary.to_string(index=False))

    print("[4/5] Exporting MILP dispatch schedule...")
    dispatch_path = output_dir / "dispatch_results.csv"
    df_results.to_csv(dispatch_path, index=False)
    print(f"-> Dispatch table saved to: {dispatch_path}")

    print("[5/5] Generating comparative charts...")
    plot_dispatch_comparison(
        df_results_mip=df_results,
        df_baseline_long=df_baseline_long,
        df_demand=df_demand,
        output_dir=output_dir,
        reserve_factor=args.reserve_factor,
    )
    plot_benchmark_impact(
        df_summary=df_summary,
        output_dir=output_dir,
    )

    print("\n=== PIPELINE FINISHED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()