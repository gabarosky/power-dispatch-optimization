import pyomo.environ as pyo
import pandas as pd

def solve_ucp(df_gen, df_demand):
    """
    Modelo UCP Avanzado con Unit Commitment, Tasas de Rampa, 
    Tiempos Mínimos y Requerimiento de Reserva Rodante (Spinning Reserve).
    """
    generadores = df_gen['generator_id'].tolist()
    T = df_demand['hour'].tolist()
    
    # Parámetros desde DataFrame
    p_min = df_gen.set_index('generator_id')['p_min'].to_dict()
    p_max = df_gen.set_index('generator_id')['p_max'].to_dict()
    costo_var = df_gen.set_index('generator_id')['cost_var'].to_dict()
    costo_fijo = df_gen.set_index('generator_id')['cost_fijo'].to_dict()
    costo_arranque = df_gen.set_index('generator_id')['cost_arranque'].to_dict()
    ramp_up = df_gen.set_index('generator_id')['ramp_up'].to_dict()
    ramp_down = df_gen.set_index('generator_id')['ramp_down'].to_dict()
    min_up = df_gen.set_index('generator_id')['min_up'].to_dict()
    
    demanda = df_demand.set_index('hour')['demand_mw'].to_dict()

    # Inicializar modelo Pyomo
    model = pyo.ConcreteModel(name="Unit_Commitment_MEM_Advanced")

    model.G = pyo.Set(initialize=generadores)
    model.T = pyo.Set(initialize=T)

    # Parámetros en Pyomo
    model.Pmin = pyo.Param(model.G, initialize=p_min)
    model.Pmax = pyo.Param(model.G, initialize=p_max)
    model.CostoVar = pyo.Param(model.G, initialize=costo_var)
    model.CostoFijo = pyo.Param(model.G, initialize=costo_fijo)
    model.CostoArranque = pyo.Param(model.G, initialize=costo_arranque)
    model.RampUp = pyo.Param(model.G, initialize=ramp_up)
    model.RampDown = pyo.Param(model.G, initialize=ramp_down)
    model.MinUp = pyo.Param(model.G, initialize=min_up)
    model.Demanda = pyo.Param(model.T, initialize=demanda)

    # Variables de Decisión
    model.u = pyo.Var(model.G, model.T, within=pyo.Binary)          # Estado (Encendido/Apagado)
    model.v = pyo.Var(model.G, model.T, within=pyo.Binary)          # Arranque (Startup)
    model.p = pyo.Var(model.G, model.T, within=pyo.NonNegativeReals) # Potencia generada (MW)
    model.r = pyo.Var(model.G, model.T, within=pyo.NonNegativeReals) # Reserva rodante aportada (MW)

    # Función Objetivo: Minimizar costos totales
    def obj_rule(m):
        return sum(
            m.CostoFijo[g] * m.u[g, t] +
            m.CostoVar[g] * m.p[g, t] +
            m.CostoArranque[g] * m.v[g, t]
            for g in m.G for t in m.T
        )
    model.Obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize)

    # --- RESTRICCIONES ---

    # 1. Balance de Demanda de Energía
    def balance_demanda_rule(m, t):
        return sum(m.p[g, t] for g in m.G) == m.Demanda[t]
    model.BalanceDemanda = pyo.Constraint(model.T, rule=balance_demanda_rule)

    # 2. Requerimiento de Reserva Rodante del Sistema (Ej: 10% de la demanda obligatorio)
    def system_reserve_rule(m, t):
        return sum(m.r[g, t] for g in m.G) >= 0.10 * m.Demanda[t]
    model.SystemReserve = pyo.Constraint(model.T, rule=system_reserve_rule)

    # 3. Límites de Capacidad Conjuntos (Potencia + Reserva <= Pmax * u)
    def capacity_reserve_rule(m, g, t):
        return m.p[g, t] + m.r[g, t] <= m.Pmax[g] * m.u[g, t]
    model.CapacityReserve = pyo.Constraint(model.G, model.T, rule=capacity_reserve_rule)

    def min_power_rule(m, g, t):
        return m.Pmin[g] * m.u[g, t] <= m.p[g, t]
    model.MinPower = pyo.Constraint(model.G, model.T, rule=min_power_rule)

    # 4. Lógica de Arranque
    def startup_logic_rule(m, g, t):
        t_list = list(m.T)
        if t == t_list[0]:
            return m.v[g, t] >= m.u[g, t]
        else:
            idx = t_list.index(t)
            t_prev = t_list[idx - 1]
            return m.v[g, t] >= m.u[g, t] - m.u[g, t_prev]
    model.StartupLogic = pyo.Constraint(model.G, model.T, rule=startup_logic_rule)

    # 5. Tiempos Mínimos de Encendido (Min Up Time)
    def min_up_rule(m, g, t):
        min_up_val = int(m.MinUp[g])
        t_list = list(m.T)
        idx = t_list.index(t)
        if idx + min_up_val <= len(t_list):
            return sum(m.u[g, t_list[i]] for i in range(idx, idx + min_up_val)) >= min_up_val * m.v[g, t]
        return pyo.Constraint.Skip
    model.MinUpConstraint = pyo.Constraint(model.G, model.T, rule=min_up_rule)

    # 6. Tasas de Rampa
    def ramp_up_rule(m, g, t):
        t_list = list(m.T)
        if t == t_list[0]:
            return pyo.Constraint.Skip
        idx = t_list.index(t)
        t_prev = t_list[idx - 1]
        return (m.p[g, t] + m.r[g, t]) - m.p[g, t_prev] <= m.RampUp[g]
    model.RampUpConstraint = pyo.Constraint(model.G, model.T, rule=ramp_up_rule)

    def ramp_down_rule(m, g, t):
        t_list = list(m.T)
        if t == t_list[0]:
            return pyo.Constraint.Skip
        idx = t_list.index(t)
        t_prev = t_list[idx - 1]
        return m.p[g, t_prev] - m.p[g, t] <= m.RampDown[g]
    model.RampDownConstraint = pyo.Constraint(model.G, model.T, rule=ramp_down_rule)

    # Resolver con HiGHS (APPSI)
    opt = pyo.SolverFactory('appsi_highs')
    results = opt.solve(model, tee=False)

    if results.solver.termination_condition == pyo.TerminationCondition.optimal:
        print(f"-> ¡Optimización avanzada exitosa! Costo Total: $ {pyo.value(model.Obj):,.2f}")
        
        results_list = []
        for t in T:
            row = {'hour': t, 'demand': demanda[t]}
            for g in generadores:
                row[f'power_{g}'] = pyo.value(model.p[g, t])
                row[f'reserve_{g}'] = pyo.value(model.r[g, t])
                row[f'status_{g}'] = pyo.value(model.u[g, t])
            results_list.append(row)
        
        df_results = pd.DataFrame(results_list)
        return df_results
    else:
        raise RuntimeError("El solver no encontró solución óptima con las nuevas restricciones.")