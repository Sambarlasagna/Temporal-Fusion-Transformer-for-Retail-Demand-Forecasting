"""Budget-constrained replenishment (MILP) and zero-waste dynamic markdown optimizer."""

from dataclasses import dataclass
import math
from typing import Callable
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass
class ReplenishmentCandidate:
    series_idx: int
    item_id: str
    store_id: str
    dept_id: str
    current_stock: float
    unit_cost: float
    sell_price: float
    lead_time_days: int
    q10: list[float]
    q50: list[float]
    q90: list[float]


def optimize_replenishment(
    candidates: list[ReplenishmentCandidate],
    budget: float,
    coverage_days: int = 7,
) -> dict:
    """
    Solve a two-tier MILP to allocate a purchasing budget across SKUs.
    Tier 1 covers expected demand up to q50; Tier 2 covers safety stock up to q90.
    """
    n = len(candidates)
    if n == 0 or budget <= 0:
        return {"orders": [], "summary": {"budget": budget, "spent": 0.0, "expected_profit": 0.0}}

    tier1_caps = np.zeros(n, dtype=float)
    tier2_caps = np.zeros(n, dtype=float)
    unit_costs = np.zeros(n, dtype=float)
    margins = np.zeros(n, dtype=float)
    q50_totals = np.zeros(n, dtype=float)
    q90_totals = np.zeros(n, dtype=float)

    for i, c in enumerate(candidates):
        horizon = min(len(c.q50), c.lead_time_days + coverage_days)
        d_q50 = float(sum(c.q50[:horizon]))
        d_q90 = float(sum(c.q90[:horizon]))
        q50_totals[i] = d_q50
        q90_totals[i] = d_q90

        need_q50 = max(0.0, math.ceil(d_q50 - c.current_stock))
        need_q90 = max(0.0, math.ceil(d_q90 - c.current_stock))
        tier1_caps[i] = need_q50
        tier2_caps[i] = max(0.0, need_q90 - need_q50)
        unit_costs[i] = max(0.01, float(c.unit_cost))
        margins[i] = max(0.01, float(c.sell_price - c.unit_cost))

    # Decision vector: [x1_0..x1_{n-1}, x2_0..x2_{n-1}]
    # Maximize 0.9 * margin * x1 + 0.35 * margin * x2  => minimize negative
    c_obj = np.concatenate([-0.90 * margins, -0.35 * margins])
    a_budget = np.concatenate([unit_costs, unit_costs]).reshape(1, -1)
    constraints = LinearConstraint(a_budget, -np.inf, float(budget))
    bounds = Bounds(lb=np.zeros(2 * n), ub=np.concatenate([tier1_caps, tier2_caps]))
    integrality = np.ones(2 * n, dtype=int)

    res = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=constraints)
    if res.success and res.x is not None:
        x1 = np.round(res.x[:n]).astype(int)
        x2 = np.round(res.x[n:]).astype(int)
    else:
        x1 = np.zeros(n, dtype=int)
        x2 = np.zeros(n, dtype=int)

    orders = []
    total_spent = 0.0
    total_profit = 0.0
    stockouts_prevented = 0

    for i, c in enumerate(candidates):
        qty = int(x1[i] + x2[i])
        cost = round(qty * unit_costs[i], 2)
        exp_sold = min(c.current_stock + qty, q50_totals[i])
        baseline_sold = min(c.current_stock, q50_totals[i])
        incremental_units = max(0.0, exp_sold - baseline_sold)
        exp_profit = round(incremental_units * margins[i], 2)

        if c.current_stock < q50_totals[i] and (c.current_stock + qty) >= q50_totals[i]:
            stockouts_prevented += 1

        total_spent += cost
        total_profit += exp_profit

        orders.append(
            {
                "series_idx": c.series_idx,
                "item_id": c.item_id,
                "store_id": c.store_id,
                "dept_id": c.dept_id,
                "current_stock": round(c.current_stock, 1),
                "demand_q50": round(q50_totals[i], 1),
                "demand_q90": round(q90_totals[i], 1),
                "recommended_qty": qty,
                "unit_cost": round(unit_costs[i], 2),
                "sell_price": round(c.sell_price, 2),
                "order_cost": cost,
                "expected_incremental_profit": exp_profit,
                "priority": "CRITICAL" if c.current_stock < q50_totals[i] else ("BUFFER" if qty > 0 else "OK"),
            }
        )

    orders.sort(key=lambda r: (r["expected_incremental_profit"], r["recommended_qty"]), reverse=True)
    return {
        "orders": orders,
        "summary": {
            "budget": round(float(budget), 2),
            "spent": round(float(total_spent), 2),
            "remaining_budget": round(max(0.0, float(budget) - float(total_spent)), 2),
            "expected_profit": round(float(total_profit), 2),
            "stockouts_prevented": int(stockouts_prevented),
            "total_units_ordered": int(sum(o["recommended_qty"] for o in orders)),
        },
    }


def optimize_markdown(
    batches: list[dict],
    forecast_fn: Callable[[int, float], dict],
    discount_tiers: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30, 0.40),
) -> list[dict]:
    """
    Sweep discount tiers through TFT's sell_price input to clear expiring perishable stock
    while maximizing net recovered revenue.
    """
    results = []
    for b in batches:
        series_idx = int(b["series_idx"])
        stock = float(b["current_stock"])
        days_left = max(1, int(b["days_to_expiry"]))
        base_price = float(b["base_price"])

        curve = []
        best_tier = None
        baseline_sold = 0.0

        for d in discount_tiers:
            new_price = round(base_price * (1.0 - d), 2)
            pred = forecast_fn(series_idx, new_price)
            exp_demand = float(sum(pred["q50"][:days_left]))
            exp_sold = min(stock, exp_demand)
            spoiled = max(0.0, stock - exp_sold)
            recovered_rev = exp_sold * new_price

            if d == 0.0:
                baseline_sold = exp_sold

            point = {
                "discount_pct": int(round(d * 100)),
                "price": new_price,
                "expected_demand": round(exp_demand, 1),
                "expected_sold": round(exp_sold, 1),
                "spoiled_units": round(spoiled, 1),
                "recovered_revenue": round(recovered_rev, 2),
            }
            curve.append(point)
            if best_tier is None or point["recovered_revenue"] > best_tier["recovered_revenue"] + 1e-6:
                best_tier = point

        waste_prevented = max(0.0, best_tier["expected_sold"] - baseline_sold)
        results.append(
            {
                "series_idx": series_idx,
                "item_id": b["item_id"],
                "store_id": b["store_id"],
                "current_stock": round(stock, 1),
                "days_to_expiry": days_left,
                "base_price": round(base_price, 2),
                "recommended_discount_pct": best_tier["discount_pct"],
                "recommended_price": best_tier["price"],
                "expected_revenue": best_tier["recovered_revenue"],
                "waste_prevented_units": round(waste_prevented, 1),
                "spoiled_after_markdown": best_tier["spoiled_units"],
                "discount_curve": curve,
            }
        )

    results.sort(key=lambda r: (r["waste_prevented_units"], r["expected_revenue"]), reverse=True)
    return results

