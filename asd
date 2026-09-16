# Economic Dispatch Optimization with Startup and Shutdown Constraints (Unit Commitment) via Mixed-Integer Programming (MIP)

[![es](https://img.shields.io/badge/lang-es-yellow.svg)](README.es.md)
[![en](https://img.shields.io/badge/lang-en-red.svg)](README.md)

*Read this in [Español](README.es.md).*

---

## ⚡ Problem Description

The **Unit Commitment and Economic Dispatch Problem (UCED)** is one of the fundamental pillars in Power System planning and operation. Its main objective is to determine the optimal hourly commitment schedule of a fleet of electric power generating units to satisfy a projected hourly demand over a given time horizon (typically 24 hours), minimizing total operational costs without violating the physical and security constraints of the grid.

In real-world electricity markets, operational decisions face significant combinatorial and economic complexity:
1. **Operational Inertia and Transition Costs:** Turning a thermal power plant on or off is neither instantaneous nor free. It involves substantial start-up costs and requires respecting minimum up-times and minimum down-times to prevent thermal and mechanical wear on the equipment.
2. **Technological Flexibility:** Heterogeneous technologies coexist with vastly different economic and operational profiles:
   * **Base Units (Steam Turbines / Rigid Combined Cycles):** They feature high capacity and low variable costs, but high start-up costs and lower ramp flexibility, often leading them to operate continuously (even during off-peak night hours) to avoid expensive transitions.
   * **Peaking Units (Open-Cycle Gas Turbines - OCGT):** They feature high variable costs but quick response times and low start-up costs, making them ideal for coming online only during peak demand hours.
3. **Generation Constraints:** Each generator must operate within its technical power limits ($P_{min}$ and $P_{max}$) when online, or produce zero power when offline.

This project implements a **Mixed-Integer Programming (MIP)** model in Python using **Pyomo**, capable of capturing non-linear production costs and temporal logical constraints, solving them exactly using high-performance optimization solvers.

---

## 📂 Repository Structure

The project is designed under a clean, modular architecture, separating data ingestion, mathematical formulation, visualization, and execution: