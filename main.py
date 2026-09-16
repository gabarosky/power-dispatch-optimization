import os
from src.data_loader import load_data
from src.model import solve_ucp
from src.visualization import plot_dispatch

def main():
    print("=== INICIANDO PIPELINE DE OPTIMIZACIÓN UCP-MEM ===")
    
    # 1. Cargar datos
    print("[1/4] Cargando datos de entrada...")
    df_gen, df_demand = load_data("data")
    
    # 2. Resolver optimización
    print("[2/4] Ejecutando modelo MILP con Pyomo e HiGHS...")
    df_results = solve_ucp(df_gen, df_demand)
    
    # 3. Guardar resultados tabulares
    print("[3/4] Exportando resultados tabulares...")
    os.makedirs("outputs", exist_ok=True)
    csv_path = "outputs/dispatch_results.csv"
    df_results.to_csv(csv_path, index=False)
    print(f"-> Tabla guardada en: {csv_path}")
    
    # 4. Generar y guardar gráficos
    print("[4/4] Generando visualizaciones...")
    plot_dispatch(df_results, "outputs")
    
    print("\n=== ¡PROCESO FINALIZADO CON ÉXITO! ===")

if __name__ == "__main__":
    main()