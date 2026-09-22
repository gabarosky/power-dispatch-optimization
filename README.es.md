# Optimización del Despacho Económico con Restricciones de Arranque y Parada (Unit Commitment) mediante Programación Entera Mixta (MIP)

## ⚡ Descripción del Problema

El **Problema de Unit Commitment y Despacho Económico (UCED)** es uno de los pilares fundamentales en la planificación y operación de los Sistemas de Potencia. Su objetivo principal es determinar la programación horaria óptima de un conjunto de unidades generadoras de energía eléctrica para satisfacer una demanda horaria proyectada a lo largo de un horizonte temporal (típicamente 24 horas), minimizando el costo total de operación sin violar las restricciones físicas y de seguridad de la red.

En el mercado eléctrico real, las decisiones operativas enfrentan una fuerte complejidad combinatoria y económica:
1. **Inercia Operativa y Costos de Transición:** Encender y apagar una central térmica no es instantáneo ni gratuito. Involucra erogaciones significativas de arranque (*start-up costs*) y requiere respetar tiempos mínimos de encendido (*min up-time*) y apagado (*min down-time*) para evitar el desgaste térmico y mecánico de los equipos.
2. **Flexibilidad Tecnológica:** Coexisten tecnologías heterogéneas con perfiles económicos y operativos muy distintos:
   * **Unidades Base (Turbinas de Vapor / Ciclos Combinados rígidos):** Poseen alta capacidad, costos variables bajos, pero costos de arranque elevados y menor flexibilidad de rampa, lo que a menudo las lleva a operar de manera continua (incluso en horas de valle nocturno) para evitar transiciones costosas.
   * **Unidades de Pico (Turbinas de Gas de Ciclo Abierto - OCGT):** Poseen costos variables elevados pero tiempos de respuesta rápidos y costos de arranque bajos, siendo ideales para entrar en servicio únicamente durante las horas de alta exigencia de demanda.
3. **Restricciones de Generación:** Cada generador debe operar dentro de sus límites técnicos de potencia ($P_{min}$ y $P_{max}$) cuando se encuentra encendido, o bien entregar potencia nula cuando está apagado.

Este proyecto implementa un modelo de **Programación Entera Mixta (MIP)** en Python utilizando **Pyomo**, capaz de capturar la dinámica no lineal de los costos de producción y las restricciones lógicas temporales, resolviéndolas de manera exacta mediante solvers de optimización de alto rendimiento.

---

## 📂 Estructura del Repositorio

El proyecto está diseñado bajo una arquitectura modular y limpia, separando la ingesta de datos, la formulación matemática, la visualización y la ejecución:
```
ucp-mem-optimizer/
│
├── data/                      # Datos de entrada (parámetros de centrales y demanda)
│   ├── demand_profile.csv
│   └── generators.csv
├── src/                       # Código fuente modular
│   ├── __init__.py
│   ├── data_loader.py         # Ingesta y preparación de datos
│   ├── model.py               # Construcción del modelo MILP en Pyomo
│   └── visualization.py       # Generación de gráficos y reportes visuales
│
├── outputs/                   # Resultados exportados (tablas CSV y gráficos)
├── notebooks/                 # Notebooks opcionales para EDA y demostraciones
├── main.py                    # Script principal de ejecución
├── requirements.txt           # Dependencias del proyecto
└── README.md                  # Documentación técnica
```

## 🛠️ Stack Tecnológico
* **Lenguaje:** Python 3.10+
* **Optimizador Algebraico:** Pyomo
* **Solver MILP:** HiGHS
* **Procesamiento de Datos:** Pandas, NumPy
* **Visualización:** Matplotlib

---

## 📐 Formulación Matemática

### Conjuntos e Índices
* $t \in \mathcal{T}$: Horas del horizonte de planificación ($t = 1, \dots, H$, con $H = 24$).
* $g \in \mathcal{G}$: Conjunto de unidades generadoras térmicas.

### Parámetros del Sistema
* $D_t$: Demanda de potencia activa en la hora $t$ [MW].
* $Pmin_g$: Potencia mínima técnica de la unidad $g$ [MW].
* $Pmax_g$: Potencia máxima de la unidad $g$ [MW].
* $Cvar_g$: Costo variable de generación de la unidad $g$ [\$/MWh].
* $Cfix_g$: Costo fijo u horario de mantenimiento/operación en vacío de la unidad $g$ [\$/h].
* $Cstart_g$: Costo fijo asociado al encendido (arranque) de la unidad $g$ [\$].
* $RU_g / RD_g$: Límites de rampa de subida y bajada (*Ramp Up / Ramp Down*).
* $UT_g / DT_g$: Tiempo mínimo de encendido y apagado consecutivos [horas].

### Variables de Decisión
* $p_{g,t} \in \mathbb{R}_{\ge 0}$: Potencia activa generada por la unidad $g$ en la hora $t$ [MW].
* $u_{g,t} \in \{0, 1\}$: Variable binaria de estado de la unidad $g$ en la hora $t$ ($1$ si está encendida, $0$ si está apagada).
* $r_{g,t} \in \mathbb{R}_{\ge 0}$: Reserva rodante (*spinning reserve*) aportada por la unidad $g$ en la hora $t$ [MW].
* $v_{g,t} \in \{0, 1\}$: Variable binaria de arranque (*startup*), toma valor $1$ si la unidad $g$ se enciende en la hora $t$.

---

### Función Objetivo
Minimizar el costo total de operación, que comprende el costo de combustible (variable), los costos fijos de mantenimiento en vacío y los costos de arranque:

$$\min \sum_{t \in \mathcal{T}} \sum_{g \in \mathcal{G}} \left( Cvar_g \cdot p_{g,t} + Cfix_g \cdot u_{g,t} + Cstart_g \cdot v_{g,t} \right)$$

---

### Restricciones del Modelo

1. **Balance de Potencia (Satisfacción de la Demanda):**
   La suma de la potencia generada por todas las unidades debe satisfacer exactamente la demanda en cada hora del horizonte:
   $$\sum_{g \in \mathcal{G}} p_{g,t} = D_t \quad \forall t \in \mathcal{T}$$

2. **Requerimiento de Reserva Rodante del Sistema:**
   Garantiza que el sistema mantenga un reaseguro operativo instantáneo (por ejemplo, un 10% de la demanda) cubierto por la capacidad libre de las unidades en servicio:
   $$\sum_{g \in \mathcal{G}} r_{g,t} \ge 0.10 \cdot D_t \quad \forall t \in \mathcal{T}$$

3. **Límites de Capacidad Conjunta (Potencia + Reserva):**
   La suma de la potencia activa y la reserva asignada a una unidad no puede superar su capacidad máxima cuando está encendida:
   $$p_{g,t} + r_{g,t} \le Pmax_g \cdot u_{g,t} \quad \forall g \in \mathcal{G}, \forall t \in \mathcal{T}$$
   $$Pmin_g \cdot u_{g,t} \le p_{g,t} \quad \forall g \in \mathcal{G}, \forall t \in \mathcal{T}$$

4. **Límites de Rampa (Subida y Bajada):**
   Agotan los incrementos y reducciones bruscas de potencia entre períodos consecutivos según la inercia mecánica de cada unidad:
   $$p_{g,t} - p_{g,t-1} \le RU_g \quad \forall g \in \mathcal{G}, \forall t \in \mathcal{T} \setminus \{1\}$$
   $$p_{g,t-1} - p_{g,t} \le RD_g \quad \forall g \in \mathcal{G}, \forall t \in \mathcal{T} \setminus \{1\}$$

5. **Lógica de Arranques (Variables Binarias de Transición):**
   Vinculación entre el estado actual y el anterior para detectar los encendidos:
   $$v_{g,t} \ge u_{g,t} - u_{g, t-1} \quad \forall g \in \mathcal{G}, \forall t \in \mathcal{T} \setminus \{1\}$$

6. **Restricciones de Tiempo Mínimo de Operación (*Min Up/Down Time*):**
   Garantizan que una unidad, una vez encendida, permanezca en dicho estado durante al menos $UT_g$ períodos consecutivos:
   $$\sum_{\tau = t}^{t + UT_g - 1} u_{g,\tau} \ge UT_g \cdot v_{g,t} \quad \forall g \in \mathcal{G}, \forall t \in \{1, \dots, H - UT_g + 1\}$$
   
   
### 🚀 Guía de Instalación y Ejecución
Clonar el repositorio:
```bash
Bash
git clone https://github.com/tu-usuario/ucp-mem-optimizer.git
cd ucp-mem-optimizer
```

Instalar las dependencias:
```
Bash
pip install -r requirements.txt
```

Ejecutar el pipeline de optimización:
```
Bash
python main.py
```
Los resultados tabulares del despacho y el gráfico de áreas apiladas se generarán automáticamente dentro de la carpeta outputs.