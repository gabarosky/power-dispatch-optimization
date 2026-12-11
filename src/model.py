from __future__ import annotations

import pandas as pd
import pyomo.environ as pyo


def solve_ucp(
    df_generators: pd.DataFrame,
    df_demand: pd.DataFrame,
    reserve_factor: float = 0.10,
) -> pd.DataFrame:
    """
    Solve the Unit Commitment and Economic Dispatch (UCED) MILP model
    using Pyomo and the HiGHS solver.
    """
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

    model = pyo.ConcreteModel(name="Unit_Commitment_Economic_Dispatch")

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

    def total_cost_rule(m: pyo.ConcreteModel):
        return sum(
            m.FixedCost[g] * m.u[g, t]
            + m.VarCost[g] * m.p[g, t]
            + m.StartupCost[g] * m.v[g, t]
            for g in m.G
            for t in m.T
        )

    model.TotalCost = pyo.Objective(rule=total_cost_rule, sense=pyo.minimize)

    def power_balance_rule(m: pyo.ConcreteModel, t: int):
        return sum(m.p[g, t] for g in m.G) == m.Demand[t]

    model.PowerBalance = pyo.Constraint(model.T, rule=power_balance_rule)

    def system_reserve_rule(m: pyo.ConcreteModel, t: int):
        return sum(m.r[g, t] for g in m.G) >= reserve_factor * m.Demand[t]

    model.SystemReserve = pyo.Constraint(model.T, rule=system_reserve_rule)

    def max_capacity_reserve_rule(m: pyo.ConcreteModel, g: str, t: int):
        return m.p[g, t] + m.r[g, t] <= m.PMax[g] * m.u[g, t]

    model.MaxCapacityReserve = pyo.Constraint(
        model.G, model.T, rule=max_capacity_reserve_rule
    )

    def min_power_rule(m: pyo.ConcreteModel, g: str, t: int):
        return m.PMin[g] * m.u[g, t] <= m.p[g, t]

    model.MinPower = pyo.Constraint(model.G, model.T, rule=min_power_rule)

    def startup_logic_rule(m: pyo.ConcreteModel, g: str, t: int):
        t_list = list(m.T)
        if t == t_list[0]:
            return m.v[g, t] >= m.u[g, t]
        prev_t = t_list[t_list.index(t) - 1]
        return m.v[g, t] >= m.u[g, t] - m.u[g, prev_t]

    model.StartupLogic = pyo.Constraint(model.G, model.T, rule=startup_logic_rule)

    def min_up_rule(m: pyo.ConcreteModel, g: str, t: int):
        min_up_hours = int(m.MinUp[g])
        t_list = list(m.T)
        idx = t_list.index(t)
        if idx + min_up_hours <= len(t_list):
            return (
                sum(m.u[g, t_list[k]] for k in range(idx, idx + min_up_hours))
                >= min_up_hours * m.v[g, t]
            )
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
        raise RuntimeError(
            f"Solver did not reach an optimal solution: {results.solver.termination_condition}"
        )

    print(f"-> MILP optimization succeeded! Total Cost: ${pyo.value(model.TotalCost):,.2f}")

    rows = []
    for t in hours:
        row = {"hour": t, "demand": demand[t]}
        for g in generators:
            row[f"power_{g}"] = pyo.value(model.p[g, t])
            row[f"reserve_{g}"] = pyo.value(model.r[g, t])
            row[f"status_{g}"] = int(round(pyo.value(model.u[g, t])))
        rows.append(row)

    return pd.DataFrame(rows)