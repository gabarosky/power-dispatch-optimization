import pandas as pd
import os

def load_data(data_dir="data"):
    """
    Carga los parámetros de los generadores y la curva de demanda desde archivos CSV.
    """
    gen_path = os.path.join(data_dir, "generators.csv")
    demand_path = os.path.join(data_dir, "demand_profile.csv")
    
    if not os.path.exists(gen_path) or not os.path.exists(demand_path):
        raise FileNotFoundError("No se encontraron los archivos CSV en la carpeta 'data/'.")
        
    df_gen = pd.read_csv(gen_path)
    df_demand = pd.read_csv(demand_path)
    
    return df_gen, df_demand