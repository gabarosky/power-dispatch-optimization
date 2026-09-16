import matplotlib.pyplot as plt
import os

def plot_dispatch(df_results, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(12, 6))
    
    hours = df_results['hour']
    demand = df_results['demand']
    
    power_cols = [col for col in df_results.columns if col.startswith('power_')]
    labels = [col.replace('power_', '') for col in power_cols]
    
    plt.stackplot(
        hours, 
        [df_results[col] for col in power_cols], 
        labels=labels,
        alpha=0.85
    )

    plt.plot(hours, demand, color='black', linewidth=2.5, linestyle='--', label='Demanda Total')
    plt.title('Programa de Despacho Económico Óptimo - Unit Commitment (UCP)', fontsize=14, fontweight='bold')
    plt.xlabel('Hora del Día', fontsize=12)
    plt.ylabel('Potencia (MW)', fontsize=12)
    plt.legend(loc='upper left', frameon=True)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, "dispatch_plot.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"-> Gráfico guardado en: {plot_path}")