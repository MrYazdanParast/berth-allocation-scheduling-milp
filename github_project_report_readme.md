# Berth Allocation & Ship Scheduling Optimization (MILP)

A Mixed-Integer Linear Programming (MILP) decision-support model for port berth allocation and vessel unloading scheduling, implemented and cross-validated in Python using **Gurobipy** and **Pyomo (CPLEX)**.

---

## 1. Problem Statement

Port terminals must assign arriving vessels to limited berths while balancing unloading efficiency, congestion (waiting time), physical compatibility, and cargo-handling capacity. This project models an operational port instance with **8 arriving ships** and **4 berths**, subject to:

- **Physical Compatibility:** A vessel can only dock at a berth whose length is at least the vessel's length.
- **Berth Occupancy Policy:** Maximum vessel limits per berth (Berths 1, 2, 4: $\le 2$ ships; Berth 3: $= 3$ ships in the baseline policy).
- **Cargo Capacity & Excess Penalties:** Each berth has a nominal cargo capacity $C_j$ and an allowable excess capacity $E_j$ available at unit cost $CE_j$.
- **Sequencing & Setup Times:** Vessels sharing a berth cannot overlap and require a berth-specific setup time $s_j$ between consecutive unloadings.
- **Priority-Based Service Levels:** Higher-priority vessels face tighter upper bounds on waiting time: $w_i \le 80(1 - \text{pri}_i)$.
- **Non-Convex Waiting Cost:** Waiting cost follows a concave piecewise-linear tariff (marginal cost decreases across waiting brackets: $25 \rightarrow 10 \rightarrow 5$ per hour).

---

## 2. Mathematical Formulation

### Decision Variables
- $x_{ij} \in \{0, 1\}$: $1$ if ship $i$ is assigned to berth $j$, $0$ otherwise.
- $y_{ii'j} \in \{0, 1\}$: $1$ if ship $i$ precedes ship $i'$ at berth $j$, $0$ otherwise.
- $\text{start}_i \ge 0$: Unloading start time of ship $i$.
- $w_i \ge 0$: Waiting time of ship $i$ ($\text{start}_i - a_i$).
- $U_j^+ \in [0, E_j]$: Excess cargo capacity utilized at berth $j$.
- $w_{i1}, w_{i2}, w_{i3} \ge 0$ and $z_{i1}, z_{i2} \in \{0, 1\}$: Auxiliary variables linearizing the concave piecewise-linear waiting cost.

### Objective Function
Minimize total operational cost (unloading + waiting + excess capacity):
$$\min Z = \sum_{i \in I}\sum_{j \in J} 5\, t_{ij}\, x_{ij} + \sum_{i \in I} \left(25 w_{i1} + 10 w_{i2} + 5 w_{i3}\right) + \sum_{j \in J} CE_j\, U_j^+$$

### Key Constraints
1. **Single Assignment:** $\sum_{j \in J} x_{ij} = 1, \quad \forall i \in I$
2. **Length Compatibility:** $x_{ij} = 0$ whenever $p_i > q_j$.
3. **Cargo Capacity:** $\sum_{i \in I} B_i x_{ij} \le C_j + U_j^+, \quad \forall j \in J$
4. **Sequencing (Tightened Big-M):**
   $$\text{start}_i + t_{ij} + s_j \le \text{start}_{i'} + M_{ii'j}(1 - y_{ii'j})$$
   where $M_{ii'j}$ is tightened using each ship's maximum feasible start time.
5. **Concave Waiting Cost Linearization:**
   Because the waiting cost has decreasing marginal slopes ($25 > 10 > 5$), minimizing it without binary indicators would incorrectly fill cheaper segments first. Binary variables $z_{i1}, z_{i2}$ enforce sequential segment activation:
   $$w_i = w_{i1} + w_{i2} + w_{i3}, \quad 10 z_{i1} \le w_{i1} \le 10, \quad 30 z_{i2} \le w_{i2} \le 30 z_{i1}, \quad w_{i3} \le 30 z_{i2}$$

---

## 3. Results & Policy Sensitivity Analysis

The model was solved to global optimality and cross-validated across **Pyomo (CPLEX)** and **Gurobipy**, yielding identical optimal schedules.

| Scenario | Berth 3 Policy | Total Cost | Total Waiting Cost | Excess Capacity Cost | Cost Reduction |
|---|---|---:|---:|---:|---:|
| **Baseline** | Exactly 3 ships (`== 3`) | **1,802.99** | 1,449.20 | 6.64 | — |
| **Relaxed Policy** | At most 3 ships (`<= 3`) | **1,605.44** | 1,260.10 | 6.64 | **-10.96%** |

**Operational Insight:** Forcing Berth 3 to handle exactly 3 ships creates a severe bottleneck for Ship 5 (waiting time of `39.36h`, cost `543.60`). Relaxing this single policy constraint shifts Ship 5 to Berth 1, cutting its waiting time nearly in half (`20.45h`) and reducing overall terminal cost by **10.96%**.

---

## 4. Model Assumptions & Limitations

- **Deterministic Parameters:** Arrival times $a_i$ and unloading durations $t_{ij}$ are assumed known with certainty. In real port operations, weather and crane breakdowns introduce stochastic delays; extending this formulation to a **two-stage stochastic MILP** or **robust optimization** model would quantify schedule resilience.
- **Static Horizon:** The model optimizes a fixed batch of 8 vessels rather than a rolling-horizon stream of arrivals.
- **Scalability:** Big-M sequencing formulations scale quadratically in binary variables $O(|I|^2 |J|)$. For larger ports ($>50$ vessels), time-indexed formulations or matheuristics (e.g., Large Neighborhood Search) would be required.

---

## 5. How to Run

```bash
pip install gurobipy pandas matplotlib
python berth_scheduling_milp.py
```

*Note: Originally developed as part of the Operations Research II course project at Sharif University of Technology (Spring 2025), and subsequently refactored for clean modular structure, tightened Big-M bounds, and automated sensitivity analysis.*