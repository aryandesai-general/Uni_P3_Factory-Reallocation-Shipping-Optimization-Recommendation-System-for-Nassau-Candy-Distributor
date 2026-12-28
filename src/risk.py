import pandas as pd


def assess_risks(
    sim: pd.DataFrame,
    recs: pd.DataFrame,
    factory_load: pd.DataFrame,
    regional_comp: pd.DataFrame,
    overload_share_pct: float = 60.0,
    min_sample_orders: int = 30,
) -> pd.DataFrame:
    alerts = []

    if sim.empty or recs.empty:
        return pd.DataFrame(columns=["Severity", "Category", "Item", "Message", "Impact"])

    for _, row in recs.iterrows():
        product = row["Product Name"]
        action = row["Action"]
        orders = int(row["Orders"])
        profit_delta = float(row["Profit Delta"])
        net_margin = float(row["Net Margin Pct"])
        curr_f = row["Current Factory"]
        rec_f = row["Recommended Factory"]

        if net_margin < 0:
            alerts.append(
                {
                    "Severity": "Critical",
                    "Category": "Profit Erosion",
                    "Item": product,
                    "Message": (
                        f"Projected net margin is {net_margin:.1f}% even at {rec_f}. "
                        "Freight cost exceeds gross profit for this low-margin SKU."
                    ),
                    "Impact": f"-${abs(row['Net Profit']):,.2f} net profit",
                }
            )
        elif action == "Reassign" and profit_delta < 0:
            alerts.append(
                {
                    "Severity": "Warning",
                    "Category": "Profit Trade-off",
                    "Item": product,
                    "Message": (
                        f"Moving from {curr_f} to {rec_f} reduces net profit by "
                        f"${abs(profit_delta):,.2f} in exchange for faster delivery."
                    ),
                    "Impact": f"-${abs(profit_delta):,.2f}",
                }
            )

        if action == "Reassign" and orders < min_sample_orders:
            alerts.append(
                {
                    "Severity": "Warning",
                    "Category": "Low Sample Confidence",
                    "Item": product,
                    "Message": (
                        f"Only {orders} historical order(s) support moving {product} "
                        f"from {curr_f} to {rec_f}. Validate demand before retooling."
                    ),
                    "Impact": f"{orders} orders",
                }
            )

        if action == "Reassign" and row["Division"] == "Chocolate" and rec_f not in {
            "Lot's O' Nuts",
            "Wicked Choccy's",
        }:
            alerts.append(
                {
                    "Severity": "Warning",
                    "Category": "Equipment Compatibility",
                    "Item": product,
                    "Message": (
                        f"{rec_f} does not currently produce Chocolate SKUs. "
                        "Verify line readiness and food-safety certification before migrating."
                    ),
                    "Impact": f"{orders:,} orders affected",
                }
            )

    for _, row in factory_load.iterrows():
        factory = row["Factory"]
        share = float(row["Recommended Share (%)"])
        curr_share = float(row["Current Share (%)"])
        change = int(row["Order Change"])

        if share >= overload_share_pct:
            alerts.append(
                {
                    "Severity": "Critical",
                    "Category": "Factory Overload Risk",
                    "Item": factory,
                    "Message": (
                        f"{factory} absorbs {share:.1f}% of all filtered orders "
                        f"(up from {curr_share:.1f}%, {change:+,} orders). "
                        "Consider enabling a capacity cap in the sidebar."
                    ),
                    "Impact": f"{share:.1f}% network share",
                }
            )
        elif share == 0 and curr_share > 0:
            alerts.append(
                {
                    "Severity": "Info",
                    "Category": "Idle Capacity / Transition",
                    "Item": factory,
                    "Message": (
                        f"All {int(row['Current Orders']):,} orders move out of {factory}. "
                        "Plan workforce transition or reassign overflow volume."
                    ),
                    "Impact": f"-{int(row['Current Orders']):,} orders",
                }
            )

    for _, row in regional_comp.iterrows():
        region = row["Region"]
        lead_saved = float(row["Lead_Saved_Days"])
        profit_delta = float(row["Profit_Delta"])

        if lead_saved < -0.1:
            alerts.append(
                {
                    "Severity": "Warning",
                    "Category": "Regional Service Trade-off",
                    "Item": region,
                    "Message": (
                        f"{region} sees an average lead-time increase of "
                        f"{abs(lead_saved):.2f} days under this configuration."
                    ),
                    "Impact": f"+{abs(lead_saved):.2f} days",
                }
            )
        elif profit_delta < -50:
            alerts.append(
                {
                    "Severity": "Warning",
                    "Category": "Regional Margin Impact",
                    "Item": region,
                    "Message": (
                        f"{region} net profit drops by ${abs(profit_delta):,.2f} "
                        "due to longer inbound routes."
                    ),
                    "Impact": f"-${abs(profit_delta):,.2f}",
                }
            )

    severity_rank = {"Critical": 0, "Warning": 1, "Info": 2}
    alert_df = pd.DataFrame(alerts)
    if alert_df.empty:
        return pd.DataFrame(columns=["Severity", "Category", "Item", "Message", "Impact"])

    alert_df["_rank"] = alert_df["Severity"].map(severity_rank)
    return alert_df.sort_values(["_rank", "Category", "Item"]).drop(columns=["_rank"]).reset_index(drop=True)
