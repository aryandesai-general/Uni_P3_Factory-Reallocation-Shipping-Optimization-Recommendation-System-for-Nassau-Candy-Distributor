import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_and_enrich_orders, load_factory_table
from src.models import train_and_save_models
from src.optimizer import (
    apply_assignment_map,
    build_factory_load_comparison,
    build_regional_comparison,
    evaluate_product_factory_matrix,
    recommend_assignments,
    run_pareto_sweep,
    summarize_comparison,
)
from src.risk import assess_risks

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "-",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

TEAL = "#059669"
SLATE = "#94A3B8"
BLUE = "#0284C7"
AMBER = "#7C3AED"
RED = "#E11D48"
DARK = "#0F172A"


def save_fig1_factory_imbalance(load_uncapped, load_cap):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True)
    x = np.arange(len(load_uncapped))
    w = 0.36

    for ax, df, title in [
        (axes[0], load_uncapped, "Unconstrained Optimum (w = 0.50)"),
        (axes[1], load_cap, "Capacity-Balanced Scenario (45% Cap, w = 0.50)"),
    ]:
        b1 = ax.bar(x - w / 2, df["Current Share (%)"], w, color=SLATE, label="Current")
        b2 = ax.bar(x + w / 2, df["Recommended Share (%)"], w, color=TEAL, label="Recommended")
        ax.set_xticks(x)
        ax.set_xticklabels(df["Factory"], rotation=22, ha="right", fontsize=9)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=DARK, pad=10)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if h >= 0.5:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.axhline(45, color=AMBER, linestyle="--", linewidth=1, alpha=0.8, label="45% Cap Guide" if ax is axes[1] else None)

    axes[0].set_ylabel("Share of Total Orders (%)", fontsize=10, color=DARK)
    axes[0].set_ylim(0, 112)
    axes[1].legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.suptitle("Factory Workload Balance: Current Static Rules vs Recommended Allocation", fontsize=13.5, fontweight="bold", color=DARK, y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_factory_imbalance.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_fig2_regional_impact(reg_cap):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    x = np.arange(len(reg_cap))
    w = 0.36

    b1 = axes[0].bar(x - w / 2, reg_cap["Current_Distance"], w, color=SLATE, label="Current")
    b2 = axes[0].bar(x + w / 2, reg_cap["Recommended_Distance"], w, color=BLUE, label="Recommended")
    axes[0].set_title("Average Shipping Distance (Miles)", fontsize=11.5, fontweight="bold", color=DARK, pad=36)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(reg_cap["Region"], fontsize=10)
    axes[0].set_ylim(0, max(reg_cap["Current_Distance"].max(), reg_cap["Recommended_Distance"].max()) * 1.24)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 28, f"{h:,.0f}", ha="center", fontsize=8)
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=9)

    b3 = axes[1].bar(x - w / 2, reg_cap["Current_Lead"], w, color=SLATE, label="Current")
    b4 = axes[1].bar(x + w / 2, reg_cap["Recommended_Lead"], w, color=TEAL, label="Recommended")
    axes[1].set_title("Average Lead Time (Days)", fontsize=11.5, fontweight="bold", color=DARK, pad=36)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(reg_cap["Region"], fontsize=10)
    axes[1].set_ylim(0, max(reg_cap["Current_Lead"].max(), reg_cap["Recommended_Lead"].max()) * 1.24)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}d", ha="center", fontsize=8)
    axes[1].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9)

    fig.suptitle("Regional Logistics Improvement Under Capacity-Balanced Plan (45% Cap)", fontsize=13.5, fontweight="bold", color=DARK, y=1.04)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_regional_distance_lead.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_fig3_profit_gains(recs_cap):
    movers = recs_cap[recs_cap["Action"] == "Reassign"].sort_values("Profit Delta", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, max(3.8, len(movers) * 0.44 + 1.0)))
    colors = [TEAL if v >= 0 else RED for v in movers["Profit Delta"]]
    bars = ax.barh(movers["Product Name"], movers["Profit Delta"], color=colors, height=0.62)
    for bar, (_, r) in zip(bars, movers.iterrows()):
        v = bar.get_width()
        label = f" ${v:,.0f}  ({r['Current Factory']} → {r['Recommended Factory']})"
        xpos = max(v, 0) + max(movers["Profit Delta"].abs().max() * 0.015, 10)
        ax.text(xpos, bar.get_y() + bar.get_height() / 2, label, va="center", fontsize=7.8, color=DARK)
    ax.set_xlabel("Expected Net Profit Change ($)", fontsize=10, color=DARK)
    ax.set_title("Expected Profit Impact of Each Recommended Reassignment (45% Cap)", fontsize=12.5, fontweight="bold", color=DARK, pad=10)
    xmax = max(movers["Profit Delta"].max(), 100) * 1.55
    xmin = min(movers["Profit Delta"].min(), 0) * 1.15
    ax.set_xlim(xmin, xmax)
    ax.axvline(0, color="#475569", linewidth=0.9)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_product_reassignment_gains.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_fig4_pareto(df, model, summary_json):
    from src.reference_data import FACTORIES, SHIP_MODE_TRANSIT_MILES_PER_DAY
    from src.data_loader import estimate_freight_cost
    fnames = list(FACTORIES.keys())
    dmat = df[[f"Dist_{f}" for f in fnames]].values
    best_dist = dmat[np.arange(len(df)), dmat.argmin(axis=1)]
    ms_freight = estimate_freight_cost(best_dist, df["Units"].values, df["Ship Mode"])
    ms_profit = float((df["Gross Profit"] - ms_freight).sum())
    speed = df["Ship Mode"].map(SHIP_MODE_TRANSIT_MILES_PER_DAY).values
    ms_lead = float(np.maximum(0.0, df["Lead Time Days"].values + (best_dist - df["Distance Miles"].values) / speed).mean())

    curr = summary_json["cap45"]["comparison"]
    unc = summary_json["uncapped"]["comparison"]
    cap = summary_json["cap45"]["comparison"]

    points = [
        ("Current Static Rules", curr["curr_avg_lead"], curr["curr_net_profit"], SLATE, (-130, -34)),
        ("Phase 1: Balanced\n(45% Cap, Single-Factory)", cap["new_avg_lead"], cap["new_net_profit"], TEAL, (14, -22)),
        ("Unconstrained\n(Single-Factory, 99% One Plant)", unc["new_avg_lead"], unc["new_net_profit"], BLUE, (-165, 22)),
        ("Phase 2 Benchmark:\nRegional Multi-Sourcing", ms_lead, ms_profit, AMBER, (16, -14)),
    ]

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    ax.plot(xs, ys, linestyle="--", color="#CBD5E1", linewidth=1.6, zorder=1)
    for label, xval, yval, color, offset in points:
        ax.scatter([xval], [yval], s=190, color=color, edgecolors="white", linewidths=1.8, zorder=3)
        ax.annotate(
            f"{label}\n({xval:.2f}d, ${yval:,.0f})",
            (xval, yval),
            textcoords="offset points",
            xytext=offset,
            fontsize=8.3,
            fontweight="bold",
            color=DARK,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=color, alpha=0.92),
        )
    ax.set_xlabel("Average Lead Time (Days) — Lower is Faster", fontsize=10, color=DARK)
    ax.set_ylabel("Total Net Profit ($) — Higher is Better", fontsize=10, color=DARK)
    ax.set_xlim(2.45, 4.22)
    ax.set_ylim(67000, 86200)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.set_title("Speed vs Profit Frontier Across Factory Allocation Strategies", fontsize=12.8, fontweight="bold", color=DARK, pad=10)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_pareto_tradeoff.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_fig5_model_metrics(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    model_names = list(metrics["models"].keys())
    maes = [metrics["models"][m]["mae"] for m in model_names]
    colors = [TEAL if m == metrics["best_model"] else SLATE for m in model_names]
    bars = axes[0].bar(model_names, maes, color=colors, width=0.56)
    axes[0].set_ylabel("Test MAE (Days)", fontsize=10, color=DARK)
    axes[0].set_title("Predictive Model Comparison (Lower MAE is Better)", fontsize=11, fontweight="bold", color=DARK)
    axes[0].set_ylim(0, max(maes) * 1.25)
    for bar, m in zip(bars, model_names):
        r2 = metrics["models"][m]["r2"]
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.3f}d\n(R²={r2:.3f})", ha="center", fontsize=8)
    axes[0].tick_params(axis="x", labelsize=8.8)

    imp = pd.DataFrame(metrics["feature_importance_rf"]).sort_values("importance", ascending=True)
    axes[1].barh(imp["feature"], imp["importance"], color=BLUE, height=0.6)
    axes[1].set_xlabel("Relative Importance (%)", fontsize=10, color=DARK)
    axes[1].set_title("Lead-Time Model Feature Importance (Random Forest)", fontsize=11, fontweight="bold", color=DARK)
    for i, v in enumerate(imp["importance"]):
        axes[1].text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=8)
    axes[1].set_xlim(0, imp["importance"].max() * 1.2)

    fig.suptitle("Predictive Modeling Validation & Drivers of Historical Lead Time", fontsize=13.5, fontweight="bold", color=DARK, y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_model_feature_importance.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_fig6_network_map(df, factories_df):
    state_agg = df.groupby("State/Province", as_index=False).agg(
        Orders=("Row ID", "count"),
        Lat=("Customer Lat", "first"),
        Lon=("Customer Lon", "first"),
        AvgDist=("Distance Miles", "mean"),
    )
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    sc = ax.scatter(
        state_agg["Lon"],
        state_agg["Lat"],
        s=np.sqrt(state_agg["Orders"]) * 18,
        c=state_agg["AvgDist"],
        cmap="viridis_r",
        alpha=0.78,
        edgecolors="white",
        linewidths=0.7,
        label="Customer States/Provinces",
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("Average Current Shipping Distance (Miles)", fontsize=9.5)

    ax.scatter(
        factories_df["Longitude"],
        factories_df["Latitude"],
        s=210,
        marker="D",
        c=TEAL,
        edgecolors="white",
        linewidths=1.4,
        zorder=5,
        label="Factory Locations",
    )
    offsets = {
        "Lot's O' Nuts": (-4, -15),
        "Wicked Choccy's": (6, -12),
        "Sugar Shack": (6, 8),
        "Secret Factory": (-12, 10),
        "The Other Factory": (8, -4),
    }
    for _, r in factories_df.iterrows():
        dx, dy = offsets.get(r["Factory"], (6, 6))
        ax.annotate(
            r["Factory"],
            (r["Longitude"], r["Latitude"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.5,
            fontweight="bold",
            color=DARK,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1", alpha=0.88),
        )
    ax.set_xlabel("Longitude", fontsize=9.5)
    ax.set_ylabel("Latitude", fontsize=9.5)
    ax.set_xlim(-130, -55)
    ax.set_ylim(24, 56.5)
    ax.set_title("Nassau Candy Distribution Footprint: Factory Hubs vs Regional Shipping Distance", fontsize=12.5, fontweight="bold", color=DARK, pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="lower left", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_north_america_network.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_enrich_orders(save_processed=True)
    factories_df = load_factory_table()
    metrics = train_and_save_models(df)

    from src.models import load_model_and_metrics
    model, _ = load_model_and_metrics()

    matrix = evaluate_product_factory_matrix(df, model=model)
    matrix.to_csv(PROJECT_ROOT / "data" / "processed" / "factory_product_matrix.csv", index=False)

    df.groupby("Region", as_index=False).agg(
        Orders=("Row ID", "count"),
        Units=("Units", "sum"),
        Sales=("Sales", "sum"),
        Gross_Profit=("Gross Profit", "sum"),
        Est_Freight=("Est Freight Cost", "sum"),
        Net_Profit=("Net Profit", "sum"),
        Gross_Margin_Pct=("Gross Margin Pct", "mean"),
        Net_Margin_Pct=("Net Margin Pct", "mean"),
        Avg_Distance_Miles=("Distance Miles", "mean"),
        Avg_Lead_Days=("Lead Time Days", "mean"),
        Est_CO2_kg=("Est CO2 kg", "sum"),
    ).round(2).to_csv(TABLES_DIR / "eda_by_region.csv", index=False)

    df.groupby("Current Factory", as_index=False).agg(
        Orders=("Row ID", "count"),
        SKUs=("Product Name", "nunique"),
        Units=("Units", "sum"),
        Sales=("Sales", "sum"),
        Gross_Profit=("Gross Profit", "sum"),
        Est_Freight=("Est Freight Cost", "sum"),
        Net_Profit=("Net Profit", "sum"),
        Avg_Distance_Miles=("Distance Miles", "mean"),
        Avg_Lead_Days=("Lead Time Days", "mean"),
        Est_CO2_kg=("Est CO2 kg", "sum"),
    ).round(2).to_csv(TABLES_DIR / "eda_by_factory.csv", index=False)

    df.groupby("Ship Mode", as_index=False).agg(
        Orders=("Row ID", "count"),
        Units=("Units", "sum"),
        Sales=("Sales", "sum"),
        Avg_Distance_Miles=("Distance Miles", "mean"),
        Avg_Lead_Days=("Lead Time Days", "mean"),
        Std_Lead_Days=("Lead Time Days", "std"),
        Est_Freight=("Est Freight Cost", "sum"),
        Net_Margin_Pct=("Net Margin Pct", "mean"),
    ).round(2).to_csv(TABLES_DIR / "eda_by_ship_mode.csv", index=False)

    df.groupby(["Division", "Product Name", "Current Factory"], as_index=False).agg(
        Orders=("Row ID", "count"),
        Units=("Units", "sum"),
        Sales=("Sales", "sum"),
        Gross_Profit=("Gross Profit", "sum"),
        Gross_Margin_Pct=("Gross Margin Pct", "mean"),
        Est_Freight=("Est Freight Cost", "sum"),
        Net_Profit=("Net Profit", "sum"),
        Net_Margin_Pct=("Net Margin Pct", "mean"),
        Avg_Distance_Miles=("Distance Miles", "mean"),
        Avg_Lead_Days=("Lead Time Days", "mean"),
    ).round(2).to_csv(TABLES_DIR / "eda_by_product.csv", index=False)

    summary_json = {}
    for label, cap in [("uncapped", 1.0), ("cap45", 0.45)]:
        recs = recommend_assignments(matrix, speed_weight=0.5, max_factory_share=cap)
        amap = dict(zip(recs["Product Name"], recs["Recommended Factory"]))
        sim = apply_assignment_map(df, amap, model=model)
        comp = summarize_comparison(sim)
        reg = build_regional_comparison(sim)
        fload = build_factory_load_comparison(sim)
        alerts = assess_risks(sim, recs, fload, reg)
        pareto = run_pareto_sweep(df, matrix, model=model, steps=11, max_factory_share=cap)

        recs.to_csv(TABLES_DIR / f"recommendations_{label}.csv", index=False)
        reg.round(3).to_csv(TABLES_DIR / f"regional_comparison_{label}.csv", index=False)
        fload.round(2).to_csv(TABLES_DIR / f"factory_load_{label}.csv", index=False)
        alerts.to_csv(TABLES_DIR / f"risk_alerts_{label}.csv", index=False)
        pareto.to_csv(TABLES_DIR / f"pareto_sweep_{label}.csv", index=False)

        summary_json[label] = {
            "comparison": {k: round(v, 4) if isinstance(v, float) else v for k, v in comp.items()},
            "reassignments": int((recs["Action"] == "Reassign").sum()),
            "alerts_by_severity": alerts["Severity"].value_counts().to_dict() if not alerts.empty else {},
        }

        if label == "uncapped":
            load_uncapped, pareto_uncapped = fload, pareto
            recs.to_csv(PROJECT_ROOT / "data" / "processed" / "recommendations_default.csv", index=False)
        else:
            load_cap, reg_cap, recs_cap, pareto_cap = fload, reg, recs, pareto

    summary_json["model"] = metrics
    (TABLES_DIR / "pipeline_summary.json").write_text(json.dumps(summary_json, indent=2))

    save_fig1_factory_imbalance(load_uncapped, load_cap)
    save_fig2_regional_impact(reg_cap)
    save_fig3_profit_gains(recs_cap)
    save_fig4_pareto(df, model, summary_json)
    save_fig5_model_metrics(metrics)
    save_fig6_network_map(df, factories_df)

    print("Pipeline completed successfully.")
    print(json.dumps(summary_json, indent=2))


if __name__ == "__main__":
    main()
