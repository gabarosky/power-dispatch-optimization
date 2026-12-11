from __future__ import annotations

from pathlib import Path
import pandas as pd

REQUIRED_GENERATOR_COLS = {
    "generator_id",
    "p_min",
    "p_max",
    "var_cost",
    "fixed_cost",
    "startup_cost",
    "ramp_up",
    "ramp_down",
    "min_up",
}
REQUIRED_DEMAND_COLS = {"hour", "demand_mw"}


def load_data(data_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate generator parameters and hourly demand profile from CSV files."""
    base_path = Path(data_dir)
    generators_path = base_path / "generators.csv"
    demand_path = base_path / "demand_profile.csv"

    if not generators_path.exists() or not demand_path.exists():
        raise FileNotFoundError(
            f"Missing required CSV files ('generators.csv', 'demand_profile.csv') in '{base_path}'."
        )

    df_generators = pd.read_csv(generators_path)
    df_demand = pd.read_csv(demand_path)

    missing_gen = REQUIRED_GENERATOR_COLS - set(df_generators.columns)
    if missing_gen:
        raise ValueError(
            f"Missing required columns in generators.csv: {sorted(missing_gen)}"
        )

    missing_demand = REQUIRED_DEMAND_COLS - set(df_demand.columns)
    if missing_demand:
        raise ValueError(
            f"Missing required columns in demand_profile.csv: {sorted(missing_demand)}"
        )

    return df_generators, df_demand