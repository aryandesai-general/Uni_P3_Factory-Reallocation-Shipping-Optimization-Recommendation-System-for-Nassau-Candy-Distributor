import numpy as np
import pandas as pd

from src.data_loader import estimate_co2_kg, estimate_freight_cost
from src.models import predict_scenario_lead_time
from src.reference_data import FACTORIES, PRODUCT_FACTORY_MAP

FACTORY_NAMES = list(FACTORIES.keys())


def evaluate_product_factory_matrix(df: pd.DataFrame, model=None) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    rows = []
    products = sorted(df["Product Name"].unique())

    for product in products:
        sub = df[df["Product Name"] == product]
        curr_factory = sub["Current Factory"].iloc[0]
        division = sub["Mapped Division"].iloc[0]
        orders = len(sub)
        units = float(sub["Units"].sum())
        sales = float(sub["Sales"].sum())
        gross_profit = float(sub["Gross Profit"].sum())
        curr_dist_mean = float(sub["Distance Miles"].mean())
        curr_lead_mean = float(sub["Lead Time Days"].mean())
        curr_net_profit = float(sub["Net Profit"].sum())
        curr_freight = float(sub["Est Freight Cost"].sum())
        curr_co2 = float(sub["Est CO2 kg"].sum())

        for factory in FACTORY_NAMES:
            cand_dist = sub[f"Dist_{factory}"].values
            cand_freight = estimate_freight_cost(cand_dist, sub["Units"].values, sub["Ship Mode"])
            cand_net_profit = sub["Gross Profit"].values - cand_freight
            cand_co2 = estimate_co2_kg(cand_dist, sub["Units"].values)

            if factory == curr_factory:
                cand_lead_mean = curr_lead_mean
                cand_net_sum = curr_net_profit
                cand_freight_sum = curr_freight
                cand_dist_mean = curr_dist_mean
                cand_co2_sum = curr_co2
            else:
                target_series = pd.Series(factory, index=sub.index)
                cand_lead_arr = predict_scenario_lead_time(model, sub, target_series)
                cand_lead_mean = float(np.mean(cand_lead_arr))
                cand_net_sum = float(np.sum(cand_net_profit))
                cand_freight_sum = float(np.sum(cand_freight))
                cand_dist_mean = float(np.mean(cand_dist))
                cand_co2_sum = float(np.sum(cand_co2))

            rows.append(
                {
                    "Product Name": product,
                    "Division": division,
                    "Orders": orders,
                    "Units": units,
                    "Sales": sales,
                    "Gross Profit": gross_profit,
                    "Current Factory": curr_factory,
                    "Candidate Factory": factory,
                    "Is Current": factory == curr_factory,
                    "Avg Distance Miles": cand_dist_mean,
                    "Total Distance Miles": cand_dist_mean * orders,
                    "Predicted Lead Time Days": cand_lead_mean,
                    "Est Freight Cost": cand_freight_sum,
                    "Net Profit": cand_net_sum,
                    "Net Margin Pct": (cand_net_sum / sales * 100.0) if sales else 0.0,
                    "Est CO2 kg": cand_co2_sum,
                    "Distance Saved Miles": curr_dist_mean - cand_dist_mean,
                    "Lead Time Saved Days": curr_lead_mean - cand_lead_mean,
                    "Profit Delta": cand_net_sum - curr_net_profit,
                    "CO2 Saved kg": curr_co2 - cand_co2_sum,
                }
            )

    return pd.DataFrame(rows)


def _minmax_normalize(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    lo = float(series.min())
    hi = float(series.max())
    if np.isclose(hi, lo):
        return pd.Series(1.0, index=series.index)
    norm = (series - lo) / (hi - lo)
    return norm if higher_is_better else 1.0 - norm


def score_matrix(matrix: pd.DataFrame, speed_weight: float = 0.5) -> pd.DataFrame:
    if matrix.empty:
        return matrix

    w_speed = float(np.clip(speed_weight, 0.0, 1.0))
    w_profit = 1.0 - w_speed

    scored = matrix.copy()
    speed_scores = []
    profit_scores = []
    composite_scores = []

    for _, group in scored.groupby("Product Name", sort=False):
        s_lead = _minmax_normalize(group["Predicted Lead Time Days"], higher_is_better=False)
        s_dist = _minmax_normalize(group["Avg Distance Miles"], higher_is_better=False)
        s_speed = 0.6 * s_lead + 0.4 * s_dist
        s_profit = _minmax_normalize(group["Net Profit"], higher_is_better=True)
        comp = w_speed * s_speed + w_profit * s_profit

        speed_scores.append(s_speed)
        profit_scores.append(s_profit)
        composite_scores.append(comp)

    scored["Speed Score"] = pd.concat(speed_scores).sort_index()
    scored["Profit Score"] = pd.concat(profit_scores).sort_index()
    scored["Composite Score"] = pd.concat(composite_scores).sort_index()
    return scored


def recommend_assignments(
    matrix: pd.DataFrame,
    speed_weight: float = 0.5,
    max_factory_share: float = 1.0,
) -> pd.DataFrame:
    scored = score_matrix(matrix, speed_weight=speed_weight)
    if scored.empty:
        return pd.DataFrame()

    total_orders = float(scored.drop_duplicates("Product Name")["Orders"].sum())
    cap_orders = total_orders * float(np.clip(max_factory_share, 0.25, 1.0))

    product_order = (
        scored.drop_duplicates("Product Name")
        .sort_values("Orders", ascending=False)["Product Name"]
        .tolist()
    )

    assigned_orders = {f: 0.0 for f in FACTORY_NAMES}
    chosen_rows = []

    for product in product_order:
        options = scored[scored["Product Name"] == product].sort_values(
            "Composite Score", ascending=False
        )
        p_orders = float(options["Orders"].iloc[0])

        pick = None
        if max_factory_share < 0.999:
            for _, row in options.iterrows():
                cand = row["Candidate Factory"]
                if assigned_orders[cand] + p_orders <= cap_orders or assigned_orders[cand] == 0:
                    pick = row
                    break
        if pick is None:
            pick = options.iloc[0]

        assigned_orders[pick["Candidate Factory"]] += p_orders
        chosen_rows.append(pick)

    recs = pd.DataFrame(chosen_rows).rename(columns={"Candidate Factory": "Recommended Factory"})
    recs["Action"] = np.where(
        recs["Current Factory"] == recs["Recommended Factory"], "Keep", "Reassign"
    )

    recs = recs.sort_values(
        ["Action", "Profit Delta", "Distance Saved Miles"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    recs["Rank"] = np.arange(1, len(recs) + 1)

    curr_score_map = (
        scored[scored["Is Current"]]
        .set_index("Product Name")["Composite Score"]
        .to_dict()
    )
    recs["Current Score"] = recs["Product Name"].map(curr_score_map)
    recs["Score Gain"] = recs["Composite Score"] - recs["Current Score"]
    recs["Total Distance Saved"] = recs["Distance Saved Miles"] * recs["Orders"]
    recs["Total Lead Time Days Saved"] = recs["Lead Time Saved Days"] * recs["Orders"]
    recs["Freight Savings"] = recs["Profit Delta"]
    return recs


def apply_assignment_map(df: pd.DataFrame, assignment_map: dict, model=None) -> pd.DataFrame:
    sim = df.copy()
    target_factory = sim["Product Name"].map(assignment_map).fillna(sim["Current Factory"])
    sim["Assigned Factory"] = target_factory

    new_dist = np.array(
        [sim[f"Dist_{f}"].values[i] for i, f in enumerate(target_factory)]
    )
    sim["Assigned Distance Miles"] = new_dist
    sim["Assigned Freight Cost"] = estimate_freight_cost(
        new_dist, sim["Units"].values, sim["Ship Mode"]
    )
    sim["Assigned Net Profit"] = sim["Gross Profit"] - sim["Assigned Freight Cost"]
    sim["Assigned CO2 kg"] = estimate_co2_kg(new_dist, sim["Units"].values)

    changed_mask = sim["Assigned Factory"] != sim["Current Factory"]
    assigned_lead = sim["Lead Time Days"].astype(float).values.copy()
    if changed_mask.any():
        sub = sim.loc[changed_mask]
        assigned_lead[changed_mask.values] = predict_scenario_lead_time(
            model, sub, sub["Assigned Factory"]
        )
    sim["Assigned Lead Time Days"] = assigned_lead
    return sim


def summarize_comparison(sim: pd.DataFrame) -> dict:
    if sim.empty:
        return {}

    curr_dist_avg = float(sim["Distance Miles"].mean())
    new_dist_avg = float(sim["Assigned Distance Miles"].mean())
    curr_dist_tot = float(sim["Distance Miles"].sum())
    new_dist_tot = float(sim["Assigned Distance Miles"].sum())
    curr_lead = float(sim["Lead Time Days"].mean())
    new_lead = float(sim["Assigned Lead Time Days"].mean())
    curr_net = float(sim["Net Profit"].sum())
    new_net = float(sim["Assigned Net Profit"].sum())
    curr_freight = float(sim["Est Freight Cost"].sum())
    new_freight = float(sim["Assigned Freight Cost"].sum())
    curr_co2 = float(sim["Est CO2 kg"].sum())
    new_co2 = float(sim["Assigned CO2 kg"].sum())
    sales = float(sim["Sales"].sum())

    return {
        "orders": int(len(sim)),
        "sales": sales,
        "curr_avg_distance": curr_dist_avg,
        "new_avg_distance": new_dist_avg,
        "distance_saved_pct": ((curr_dist_avg - new_dist_avg) / curr_dist_avg * 100.0)
        if curr_dist_avg
        else 0.0,
        "curr_total_distance": curr_dist_tot,
        "new_total_distance": new_dist_tot,
        "curr_avg_lead": curr_lead,
        "new_avg_lead": new_lead,
        "lead_saved_days": curr_lead - new_lead,
        "lead_saved_pct": ((curr_lead - new_lead) / curr_lead * 100.0) if curr_lead else 0.0,
        "curr_net_profit": curr_net,
        "new_net_profit": new_net,
        "profit_delta": new_net - curr_net,
        "profit_delta_pct": ((new_net - curr_net) / abs(curr_net) * 100.0) if curr_net else 0.0,
        "curr_net_margin_pct": (curr_net / sales * 100.0) if sales else 0.0,
        "new_net_margin_pct": (new_net / sales * 100.0) if sales else 0.0,
        "curr_freight": curr_freight,
        "new_freight": new_freight,
        "freight_saved_pct": ((curr_freight - new_freight) / curr_freight * 100.0)
        if curr_freight
        else 0.0,
        "curr_co2_kg": curr_co2,
        "new_co2_kg": new_co2,
        "co2_saved_pct": ((curr_co2 - new_co2) / curr_co2 * 100.0) if curr_co2 else 0.0,
    }


def run_pareto_sweep(df: pd.DataFrame, matrix: pd.DataFrame, model=None, steps: int = 11, max_factory_share: float = 1.0) -> pd.DataFrame:
    rows = []
    for w in np.linspace(0.0, 1.0, steps):
        recs = recommend_assignments(matrix, speed_weight=float(w), max_factory_share=max_factory_share)
        amap = dict(zip(recs["Product Name"], recs["Recommended Factory"]))
        sim = apply_assignment_map(df, amap, model=model)
        s = summarize_comparison(sim)
        rows.append(
            {
                "Speed Weight": round(float(w), 2),
                "Profit Weight": round(float(1.0 - w), 2),
                "Avg Lead Time (Days)": round(s["new_avg_lead"], 3),
                "Avg Distance (Miles)": round(s["new_avg_distance"], 1),
                "Net Profit ($)": round(s["new_net_profit"], 2),
                "Profit Gain ($)": round(s["profit_delta"], 2),
                "Distance Saved (%)": round(s["distance_saved_pct"], 2),
                "CO2 Saved (kg)": round(s["curr_co2_kg"] - s["new_co2_kg"], 1),
                "Reassignments": int((recs["Action"] == "Reassign").sum()),
            }
        )
    return pd.DataFrame(rows)


def build_regional_comparison(sim: pd.DataFrame) -> pd.DataFrame:
    return (
        sim.groupby("Region", as_index=False)
        .agg(
            Orders=("Row ID", "count"),
            Current_Lead=("Lead Time Days", "mean"),
            Recommended_Lead=("Assigned Lead Time Days", "mean"),
            Current_Distance=("Distance Miles", "mean"),
            Recommended_Distance=("Assigned Distance Miles", "mean"),
            Current_Net_Profit=("Net Profit", "sum"),
            Recommended_Net_Profit=("Assigned Net Profit", "sum"),
        )
        .assign(
            Lead_Saved_Days=lambda d: d["Current_Lead"] - d["Recommended_Lead"],
            Distance_Saved_Miles=lambda d: d["Current_Distance"] - d["Recommended_Distance"],
            Profit_Delta=lambda d: d["Recommended_Net_Profit"] - d["Current_Net_Profit"],
        )
    )


def build_factory_load_comparison(sim: pd.DataFrame) -> pd.DataFrame:
    curr = sim.groupby("Current Factory").size().rename("Current Orders")
    new = sim.groupby("Assigned Factory").size().rename("Recommended Orders")
    out = pd.DataFrame(index=FACTORY_NAMES).join(curr).join(new).fillna(0).reset_index()
    out = out.rename(columns={"index": "Factory"})
    total = out["Current Orders"].sum() or 1.0
    out["Current Share (%)"] = out["Current Orders"] / total * 100.0
    out["Recommended Share (%)"] = out["Recommended Orders"] / total * 100.0
    out["Order Change"] = out["Recommended Orders"] - out["Current Orders"]
    return out


def get_current_assignment_map() -> dict:
    return {p: f for p, (_, f) in PRODUCT_FACTORY_MAP.items()}
