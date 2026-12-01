"""
Berth Allocation and Ship Scheduling Optimization (MILP)
========================================================
Formulates and solves a Mixed-Integer Linear Programming (MILP) model for
assigning arriving vessels to port berths and sequencing unloading operations.

Key modeling features:
- Vessel-berth length compatibility and berth occupancy policies
- Nominal cargo capacity with penalized excess capacity
- Sequence-dependent setup times using tightened Big-M constraints
- Priority-based upper bounds on vessel waiting times
- Exact linearization of a concave piecewise-linear waiting cost function
- Policy sensitivity analysis (mandatory vs. relaxed Berth 3 utilization)
- Clean Gantt chart visualization with matplotlib
"""

from dataclasses import dataclass
from typing import Dict, Tuple

import gurobipy as gp
from gurobipy import GRB
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd


@dataclass(frozen=True)
class PortData:
    ships: Tuple[int, ...]
    berths: Tuple[int, ...]
    cargo_volume: Dict[int, float]
    unloading_time: Dict[Tuple[int, int], float]
    nominal_capacity: Dict[int, float]
    max_excess_capacity: Dict[int, float]
    excess_capacity_cost: Dict[int, float]
    ship_length: Dict[int, float]
    berth_length: Dict[int, float]
    setup_time: Dict[int, float]
    priority: Dict[int, float]
    arrival_time: Dict[int, float]
    unloading_cost_per_hour: float = 5.0


def load_port_data() -> PortData:
    """Returns the benchmark port instance (8 ships, 4 berths)."""
    ships = tuple(range(1, 9))
    berths = tuple(range(1, 5))

    # Unloading times t[i, j] ordered from Ship 1 to Ship 8
    raw_unloading = {
        1: [9.31, 8.50, 9.72, 9.35, 8.27, 9.23, 9.88, 8.63],
        2: [8.32, 9.91, 9.21, 8.91, 9.54, 8.09, 8.61, 9.10],
        3: [9.04, 9.99, 8.76, 9.37, 9.96, 8.01, 8.73, 8.87],
        4: [8.66, 8.09, 8.57, 9.32, 9.94, 8.27, 9.80, 8.13],
    }
    unloading_time = {
        (i, j): raw_unloading[j][i - 1]
        for j in berths
        for i in ships
    }

    return PortData(
        ships=ships,
        berths=berths,
        cargo_volume={1: 6, 2: 18, 3: 20, 4: 5, 5: 11, 6: 19, 7: 20, 8: 13},
        unloading_time=unloading_time,
        nominal_capacity={1: 57, 2: 40, 3: 52, 4: 30},
        max_excess_capacity={1: 29, 2: 15, 3: 49, 4: 17},
        excess_capacity_cost={1: 5.87, 2: 5.88, 3: 8.86, 4: 6.64},
        ship_length={1: 114, 2: 126, 3: 115, 4: 102, 5: 102, 6: 131, 7: 119, 8: 138},
        berth_length={1: 118, 2: 236, 3: 120, 4: 138},
        setup_time={1: 6.92, 2: 9.73, 3: 9.56, 4: 5.75},
        priority={
            1: 0.964, 2: 0.773, 3: 0.442, 4: 0.982,
            5: 0.191, 6: 0.349, 7: 0.970, 8: 0.446,
        },
        arrival_time={
            1: 4.77, 2: 1.00, 3: 3.65, 4: 6.05,
            5: 1.87, 6: 2.12, 7: 4.62, 8: 6.60,
        },
    )


def solve_berth_scheduling(
    data: PortData,
    enforce_berth3_exact: bool = True,
    verbose: bool = False,
) -> Tuple[gp.Model, pd.DataFrame, pd.DataFrame]:
    """
    Builds and solves the Berth Allocation & Scheduling MILP in Gurobi.

    Args:
        data: PortData instance.
        enforce_berth3_exact: If True, Berth 3 must serve exactly 3 ships.
                              If False, Berth 3 may serve at most 3 ships.
        verbose: Whether to display Gurobi solver logs.
    """
    I, J = data.ships, data.berths
    m = gp.Model("BerthAllocationScheduling")
    m.Params.OutputFlag = 1 if verbose else 0

    # --- Decision Variables ---
    x = m.addVars(I, J, vtype=GRB.BINARY, name="x")
    y_idx = [(i, i2, j) for i in I for i2 in I if i != i2 for j in J]
    y = m.addVars(y_idx, vtype=GRB.BINARY, name="y")

    start = m.addVars(I, lb=0.0, vtype=GRB.CONTINUOUS, name="start")
    w = m.addVars(I, lb=0.0, vtype=GRB.CONTINUOUS, name="w")
    u_plus = m.addVars(
        J, lb=0.0, ub=data.max_excess_capacity, vtype=GRB.CONTINUOUS, name="u_plus"
    )

    # Piecewise-linear concave waiting cost segments:
    # Segment 1: [0, 10]   at slope 25
    # Segment 2: (10, 40]  at slope 10  (width = 30)
    # Segment 3: (40, 70]  at slope 5   (width = 30)
    w1 = m.addVars(I, lb=0.0, ub=10.0, vtype=GRB.CONTINUOUS, name="w1")
    w2 = m.addVars(I, lb=0.0, vtype=GRB.CONTINUOUS, name="w2")
    w3 = m.addVars(I, lb=0.0, vtype=GRB.CONTINUOUS, name="w3")
    z1 = m.addVars(I, vtype=GRB.BINARY, name="z1")
    z2 = m.addVars(I, vtype=GRB.BINARY, name="z2")
    wait_cost = m.addVars(I, lb=0.0, vtype=GRB.CONTINUOUS, name="wait_cost")

    # --- Objective Function ---
    unload_cost = gp.quicksum(
        data.unloading_cost_per_hour * data.unloading_time[i, j] * x[i, j]
        for i in I for j in J
    )
    total_wait_cost = gp.quicksum(wait_cost[i] for i in I)
    excess_cost = gp.quicksum(data.excess_capacity_cost[j] * u_plus[j] for j in J)

    m.setObjective(unload_cost + total_wait_cost + excess_cost, GRB.MINIMIZE)

    # --- Constraints ---
    # 1. Each ship is assigned to exactly one berth
    m.addConstrs((gp.quicksum(x[i, j] for j in J) == 1 for i in I), name="assign_once")

    # 2. Berth occupancy limits
    m.addConstr(gp.quicksum(x[i, 1] for i in I) <= 2, name="berth_cap_1")
    m.addConstr(gp.quicksum(x[i, 2] for i in I) <= 2, name="berth_cap_2")
    if enforce_berth3_exact:
        m.addConstr(gp.quicksum(x[i, 3] for i in I) == 3, name="berth_cap_3_exact")
    else:
        m.addConstr(gp.quicksum(x[i, 3] for i in I) <= 3, name="berth_cap_3_relaxed")
    m.addConstr(gp.quicksum(x[i, 4] for i in I) <= 2, name="berth_cap_4")

    # 3. Vessel-berth length compatibility (fix infeasible assignments to 0)
    for i in I:
        for j in J:
            if data.ship_length[i] > data.berth_length[j]:
                x[i, j].UB = 0.0

    # 4. Cargo capacity with penalized excess capacity (non-redundant formulation)
    m.addConstrs(
        (
            gp.quicksum(data.cargo_volume[i] * x[i, j] for i in I)
            <= data.nominal_capacity[j] + u_plus[j]
            for j in J
        ),
        name="cargo_capacity",
    )

    # 5. Arrival time and waiting time bounds
    m.addConstrs((start[i] >= data.arrival_time[i] for i in I), name="after_arrival")
    m.addConstrs((w[i] == start[i] - data.arrival_time[i] for i in I), name="wait_def")
    m.addConstrs(
        (w[i] <= 80.0 * (1.0 - data.priority[i]) for i in I),
        name="priority_wait_limit",
    )

    # 6. Non-overlapping sequencing constraints with tightened Big-M
    max_start = {i: data.arrival_time[i] + 80.0 * (1.0 - data.priority[i]) for i in I}
    for i, i2, j in y_idx:
        big_m = max_start[i] + data.unloading_time[i, j] + data.setup_time[j] - data.arrival_time[i2]
        m.addConstr(
            start[i] + data.unloading_time[i, j] + data.setup_time[j]
            <= start[i2] + big_m * (1 - y[i, i2, j]),
            name=f"seq_time_{i}_{i2}_{j}",
        )

    # Add symmetric sequencing activation constraints once per unordered pair (i < i2)
    for i in I:
        for i2 in I:
            if i < i2:
                for j in J:
                    m.addConstr(
                        x[i, j] + x[i2, j] - 1 <= y[i, i2, j] + y[i2, i, j],
                        name=f"seq_act_lb_{i}_{i2}_{j}",
                    )
                    m.addConstr(
                        y[i, i2, j] + y[i2, i, j] <= x[i, j],
                        name=f"seq_act_ub1_{i}_{i2}_{j}",
                    )
                    m.addConstr(
                        y[i, i2, j] + y[i2, i, j] <= x[i2, j],
                        name=f"seq_act_ub2_{i}_{i2}_{j}",
                    )

    # 7. Exact linearization of concave piecewise-linear waiting cost
    m.addConstrs((w[i] == w1[i] + w2[i] + w3[i] for i in I), name="wait_split")
    m.addConstrs((w1[i] >= 10.0 * z1[i] for i in I), name="w1_lb")
    m.addConstrs((w2[i] >= 30.0 * z2[i] for i in I), name="w2_lb")
    m.addConstrs((w2[i] <= 30.0 * z1[i] for i in I), name="w2_ub")
    m.addConstrs((w3[i] <= 30.0 * z2[i] for i in I), name="w3_ub")
    m.addConstrs(
        (wait_cost[i] == 25.0 * w1[i] + 10.0 * w2[i] + 5.0 * w3[i] for i in I),
        name="wait_cost_def",
    )

    m.optimize()

    if m.status != GRB.OPTIMAL:
        raise RuntimeError(f"Optimization ended with status {m.status}")

    # --- Extract Structured Results ---
    schedule_rows = []
    for i in I:
        assigned_berth = next(j for j in J if x[i, j].X > 0.5)
        schedule_rows.append(
            {
                "Ship": i,
                "Berth": assigned_berth,
                "Arrival": data.arrival_time[i],
                "Start": round(start[i].X, 2),
                "Unloading": data.unloading_time[i, assigned_berth],
                "End": round(start[i].X + data.unloading_time[i, assigned_berth], 2),
                "Wait": round(w[i].X, 2),
                "Priority": data.priority[i],
                "Cargo": data.cargo_volume[i],
                "WaitCost": round(wait_cost[i].X, 2),
            }
        )
    df_schedule = pd.DataFrame(schedule_rows).sort_values(["Berth", "Start"]).reset_index(drop=True)

    capacity_rows = [
        {
            "Berth": j,
            "NominalCapacity": data.nominal_capacity[j],
            "MaxExcess": data.max_excess_capacity[j],
            "UsedExcess": round(u_plus[j].X, 2),
            "ExcessCost": round(u_plus[j].X * data.excess_capacity_cost[j], 2),
        }
        for j in J
    ]
    df_capacity = pd.DataFrame(capacity_rows)

    return m, df_schedule, df_capacity


def plot_gantt_chart(
    df_schedule: pd.DataFrame,
    total_cost: float,
    title: str,
    save_path: str | None = None,
) -> None:
    """Generates a clean, non-overlapping Gantt chart of the optimal berth schedule."""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bar_height = 0.55

    for _, row in df_schedule.iterrows():
        y_pos = row["Berth"]
        # Waiting bar
        if row["Wait"] > 1e-3:
            ax.barh(
                y_pos,
                row["Wait"],
                left=row["Arrival"],
                height=bar_height,
                color="#e2e8f0",
                edgecolor="#475569",
                hatch="//",
                alpha=0.85,
            )
        # Unloading bar
        ax.barh(
            y_pos,
            row["Unloading"],
            left=row["Start"],
            height=bar_height,
            color="#2563eb",
            edgecolor="#0f172a",
            alpha=0.9,
        )
        # Ship label centered inside unloading bar
        ax.text(
            row["Start"] + row["Unloading"] / 2,
            y_pos,
            f"S{int(row['Ship'])}\n({row['Unloading']:.1f}h)",
            ha="center",
            va="center",
            color="white",
            fontsize=8.5,
            fontweight="bold",
        )
        # Arrival marker
        ax.plot(row["Arrival"], y_pos, marker="o", color="#dc2626", markersize=5, zorder=5)

    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels([f"Berth {j}" for j in [1, 2, 3, 4]])
    ax.set_xlabel("Time (hours)", fontsize=10, labelpad=8)
    ax.set_ylabel("Port Berth", fontsize=10)
    ax.set_title(f"{title}  |  Total Cost: {total_cost:.2f}", fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_xlim(0, df_schedule["End"].max() + 2)

    legend_handles = [
        mpatches.Patch(facecolor="#2563eb", edgecolor="#0f172a", label="Unloading Time"),
        mpatches.Patch(facecolor="#e2e8f0", edgecolor="#475569", hatch="//", label="Waiting Time"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#dc2626", markersize=6, label="Arrival Time"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200)
    plt.show()


if __name__ == "__main__":
    port_data = load_port_data()

    # Scenario 1: Baseline policy (Berth 3 must serve exactly 3 ships)
    m_base, df_base, cap_base = solve_berth_scheduling(port_data, enforce_berth3_exact=True)
    print(f"=== BASELINE OPTIMAL COST: {m_base.objVal:.2f} ===")
    print(df_base.to_string(index=False))
    print("\nBerth Capacity Utilization (Baseline):")
    print(cap_base.to_string(index=False))

    # Scenario 2: Relaxed policy (Berth 3 serves at most 3 ships)
    m_rel, df_rel, cap_rel = solve_berth_scheduling(port_data, enforce_berth3_exact=False)
    savings = (m_base.objVal - m_rel.objVal) / m_base.objVal * 100
    print(f"\n=== RELAXED POLICY OPTIMAL COST: {m_rel.objVal:.2f} (Savings: {savings:.2f}%) ===")
    print(df_rel.to_string(index=False))

    plot_gantt_chart(df_base, m_base.objVal, "Baseline Berth Schedule", save_path="gantt_baseline.png")
    plot_gantt_chart(df_rel, m_rel.objVal, "Relaxed Policy Berth Schedule", save_path="gantt_relaxed.png")