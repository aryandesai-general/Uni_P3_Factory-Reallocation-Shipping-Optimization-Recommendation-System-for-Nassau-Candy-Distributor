from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import streamlit as st

from src.charts import (
    chart_factory_load_balance,
    chart_factory_simulator_comparison,
    chart_feature_importance,
    chart_impact_bubble,
    chart_lead_time_distribution,
    chart_network_map,
    chart_pareto_tradeoff,
    chart_product_factory_heatmap,
    chart_recommendation_gains,
    chart_regional_distance_comparison,
    chart_regional_lead_comparison,
)
from src.data_loader import load_and_enrich_orders, load_factory_table
from src.models import load_model_and_metrics, train_and_save_models
from src.optimizer import (
    FACTORY_NAMES,
    apply_assignment_map,
    build_factory_load_comparison,
    build_regional_comparison,
    evaluate_product_factory_matrix,
    recommend_assignments,
    run_pareto_sweep,
    score_matrix,
    summarize_comparison,
)
from src.reference_data import BASE_FREIGHT_RATE_PER_UNIT_MILE, CO2_KG_PER_TON_MILE, EST_UNIT_WEIGHT_LBS, FACTORIES
from src.risk import assess_risks
from src.themes import THEME as T

st.set_page_config(
    page_title="Nassau Candy Logistics Command",
    page_icon="🍬",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRESETS = {
    "Balanced": (0.50, 45),
    "Max Profit": (0.10, 45),
    "Fastest": (0.95, 45),
    "No Cap": (0.50, 100),
}


def fmt_signed_usd(val: float) -> str:
    return f"+${val:,.0f}" if val >= 0 else f"-${abs(val):,.0f}"


@st.cache_data(show_spinner=False)
def get_base_data():
    df = load_and_enrich_orders(save_processed=False)
    factories = load_factory_table()
    return df, factories


@st.cache_resource(show_spinner="Preparing predictive model...")
def get_model_bundle():
    model, metrics = load_model_and_metrics()
    if model is None or metrics is None:
        df, _ = get_base_data()
        metrics = train_and_save_models(df, save_to_disk=False)
        model = metrics.pop("_fitted_model")
    return model, metrics


@st.cache_data(show_spinner=False)
def compute_matrix_cached(regions: tuple, ship_modes: tuple, _df: pd.DataFrame, _model):
    filtered = _df[
        _df["Region"].isin(regions) & _df["Ship Mode"].isin(ship_modes)
    ].copy()
    matrix = evaluate_product_factory_matrix(filtered, model=_model)
    return filtered, matrix


if "preset_speed" not in st.session_state:
    st.session_state["preset_speed"] = 0.50
if "preset_cap" not in st.session_state:
    st.session_state["preset_cap"] = 45

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: {T['bg']}; color: {T['text']}; }}
    .block-container {{ padding-top: 2.1rem; padding-bottom: 2.2rem; max-width: 1320px; }}
    header[data-testid="stHeader"] {{ background: {T['bg']} !important; }}
    #MainMenu, footer,
    [data-testid="stDeployButton"],
    [data-testid="stToolbarActions"],
    [data-testid="stMainMenu"],
    [data-testid="stElementToolbar"] {{
        display: none !important;
        visibility: hidden !important;
    }}

    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {T['sidebar_top']} 0%, {T['sidebar_bot']} 100%);
        border-right: 1px solid {T['border']};
    }}
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{ padding-top: 1.0rem; }}
    [data-testid="stSidebar"] hr {{ border-color: {T['border']}; margin: 0.7rem 0; }}
    [data-testid="stSidebar"] .stMultiSelect span[data-baseweb="tag"] {{
        background-color: #065F46 !important;
        color: #ECFDF5 !important;
    }}
    [data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg {{
        stroke: {T['muted']} !important;
        fill: transparent !important;
    }}
    [data-testid="stSidebar"] button[kind="secondary"] {{
        background: #111827 !important;
        border: 1px solid #1F2D45 !important;
        color: #E2E8F0 !important;
        border-radius: 9px !important;
        font-size: 0.78rem !important;
        padding: 0.35rem 0.25rem !important;
    }}
    [data-testid="stSidebar"] button[kind="secondary"]:hover {{
        border-color: {T['primary']} !important;
        color: {T['primary']} !important;
    }}

    .hero-wrap {{
        background: {T['hero_grad']};
        border: 1px solid rgba(16, 185, 129, 0.28);
        border-radius: 18px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1rem;
        color: #FFFFFF;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
    }}
    .hero-title {{ font-size: 1.68rem; font-weight: 800; margin: 0 0 0.28rem 0; letter-spacing: -0.025em; line-height: 1.15; }}
    .hero-sub {{ font-size: 0.92rem; color: #D1FAE5; margin: 0; }}

    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
        gap: 0.78rem;
        margin-bottom: 0.85rem;
    }}
    .kpi-card {{
        background: {T['card']};
        border: 1px solid {T['border']};
        border-top: 3px solid {T['primary']};
        border-radius: 14px;
        padding: 0.9rem 1rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.22);
    }}
    .kpi-label {{ color: {T['muted']}; font-weight: 600; font-size: 0.77rem; margin-bottom: 0.2rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-value {{ color: {T['text']}; font-size: 1.48rem; font-weight: 800; line-height: 1.2; margin-bottom: 0.38rem; }}
    .kpi-pill {{ display: inline-block; font-size: 0.73rem; font-weight: 700; padding: 2px 9px; border-radius: 999px; }}
    .pill-good {{ background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.3); }}
    .pill-bad {{ background: rgba(244, 63, 94, 0.16); color: #FB7185; border: 1px solid rgba(244, 63, 94, 0.3); }}

    .pulse-card {{
        background: {T['card']};
        border: 1px solid {T['border']};
        border-radius: 14px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 1rem;
    }}
    .pulse-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
        gap: 0.85rem;
        margin-top: 0.55rem;
    }}
    .pulse-head {{ display: flex; justify-content: space-between; font-size: 0.77rem; color: {T['muted']}; margin-bottom: 4px; }}
    .pulse-head strong {{ color: {T['text']}; }}
    .bar-track {{ height: 7px; background: #1E293B; border-radius: 999px; overflow: hidden; }}
    .bar-fill {{ height: 100%; border-radius: 999px; }}

    .callout {{
        background: {T['callout_bg']};
        border: 1px solid {T['border']};
        border-left: 4px solid {T['primary']};
        border-radius: 10px;
        padding: 0.82rem 1rem;
        margin-bottom: 1rem;
        color: {T['text']};
        font-size: 0.92rem;
    }}

    .deck-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 0.7rem;
        margin: 0.25rem 0 1rem 0;
    }}
    .fac-card {{
        background: {T['card']};
        border: 1px solid {T['border']};
        border-radius: 12px;
        padding: 0.75rem 0.85rem;
    }}
    .fac-name {{ font-size: 0.82rem; font-weight: 700; color: {T['text']}; margin-bottom: 2px; }}
    .fac-hub {{ font-size: 0.7rem; color: {T['muted']}; margin-bottom: 0.45rem; }}
    .fac-share {{ font-size: 1.15rem; font-weight: 800; color: {T['primary']}; }}
    .fac-delta {{ font-size: 0.72rem; color: {T['muted']}; margin-bottom: 0.4rem; }}

    .legend-pills {{ display: flex; gap: 0.8rem; align-items: center; font-size: 0.8rem; color: {T['muted']}; margin-bottom: 0.5rem; }}
    .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 999px; margin-right: 4px; }}

    [data-testid="stPlotlyChart"] {{
        background: {T['card']};
        border: 1px solid {T['border']};
        border-radius: 14px;
        padding: 0.35rem 0.35rem 0.15rem 0.35rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
    }}

    .alert-card {{
        border-radius: 12px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.65rem;
        border: 1px solid {T['border']};
        background: {T['card']};
    }}
    .alert-critical {{ border-left: 4px solid {T['danger']}; background: rgba(244, 63, 94, 0.08); }}
    .alert-warning {{ border-left: 4px solid {T['accent']}; background: rgba(139, 92, 246, 0.08); }}
    .alert-info {{ border-left: 4px solid {T['secondary']}; background: rgba(56, 189, 248, 0.08); }}
    .badge {{
        display: inline-block; padding: 2px 8px; border-radius: 999px;
        font-size: 0.69rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.04em; margin-right: 0.45rem;
    }}
    .badge-critical {{ background: rgba(244, 63, 94, 0.2); color: #FDA4AF; }}
    .badge-warning {{ background: rgba(139, 92, 246, 0.22); color: #C4B5FD; }}
    .badge-info {{ background: rgba(56, 189, 248, 0.2); color: #7DD3FC; }}

    button[data-baseweb="tab"] {{ font-weight: 600; color: {T['muted']}; }}
    button[data-baseweb="tab"][aria-selected="true"] {{ color: {T['primary']}; }}
    button[data-testid="stTabsScrollButton"] {{
        background: {T['card']} !important;
        color: {T['text']} !important;
        border: 1px solid {T['border']} !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

df_all, factories_df = get_base_data()
model, model_metrics = get_model_bundle()

all_regions = sorted(df_all["Region"].unique())
all_modes = sorted(df_all["Ship Mode"].unique())

with st.sidebar:
    st.markdown("### Command Controls")
    st.caption("Quick Decision Mode")
    p1, p2 = st.columns(2)
    if p1.button("Balanced", width="stretch"):
        st.session_state["preset_speed"], st.session_state["preset_cap"] = PRESETS["Balanced"]
    if p2.button("Max Profit", width="stretch"):
        st.session_state["preset_speed"], st.session_state["preset_cap"] = PRESETS["Max Profit"]
    p3, p4 = st.columns(2)
    if p3.button("Fastest", width="stretch"):
        st.session_state["preset_speed"], st.session_state["preset_cap"] = PRESETS["Fastest"]
    if p4.button("No Cap", width="stretch"):
        st.session_state["preset_speed"], st.session_state["preset_cap"] = PRESETS["No Cap"]

    st.divider()
    selected_regions = st.multiselect("Regions", all_regions, default=all_regions)
    selected_modes = st.multiselect("Ship Modes", all_modes, default=all_modes)

    if not selected_regions or not selected_modes:
        st.warning("Select at least one region and one ship mode.")
        st.stop()

    filtered_df, base_matrix = compute_matrix_cached(
        tuple(selected_regions), tuple(selected_modes), df_all, model
    )

    if filtered_df.empty or base_matrix.empty:
        st.warning("No orders match the selected filters. Choose another region or ship mode.")
        st.stop()

    available_products = sorted(filtered_df["Product Name"].unique())
    default_prod_idx = (
        available_products.index("Wonka Bar - Fudge Mallows")
        if "Wonka Bar - Fudge Mallows" in available_products
        else 0
    )
    selected_product = st.selectbox("Product Focus", available_products, index=default_prod_idx)

    st.divider()
    speed_weight = st.slider(
        "Speed vs Profit Priority",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
        key="preset_speed",
        help="0.0 optimizes for net profit. 1.0 optimizes for speed and shorter routes.",
    )
    st.caption(f"**{speed_weight * 100:.0f}% Speed** · **{(1 - speed_weight) * 100:.0f}% Profit**")

    max_share_pct = st.slider(
        "Max Share per Factory (%)",
        min_value=35,
        max_value=100,
        step=5,
        key="preset_cap",
        help="Prevents overloading one central plant. Set to 100% to see the unconstrained optimum.",
    )
    max_factory_share = max_share_pct / 100.0

    st.divider()
    st.caption(
        f"**{len(filtered_df):,}** orders · **{len(available_products)}** SKUs · **{filtered_df['Units'].sum():,}** units"
    )

scored_matrix = score_matrix(base_matrix, speed_weight=speed_weight)
recs_df = recommend_assignments(base_matrix, speed_weight=speed_weight, max_factory_share=max_factory_share)
assignment_map = dict(zip(recs_df["Product Name"], recs_df["Recommended Factory"]))
sim_df = apply_assignment_map(filtered_df, assignment_map, model=model)
summary = summarize_comparison(sim_df)
regional_comp = build_regional_comparison(sim_df)
factory_load = build_factory_load_comparison(sim_df)
risk_df = assess_risks(sim_df, recs_df, factory_load, regional_comp)

st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-title">Nassau Candy Logistics Command</div>
        <div class="hero-sub">Predictive factory routing, live scenario modeling, and margin-safe reallocation across North America.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

dist_pill_cls = "pill-good" if summary["distance_saved_pct"] >= 0 else "pill-bad"
dist_pill_txt = (
    f"↓ {summary['distance_saved_pct']:.1f}% shorter"
    if summary["distance_saved_pct"] >= 0
    else f"↑ {abs(summary['distance_saved_pct']):.1f}% longer"
)
lead_pill_cls = "pill-good" if summary["lead_saved_days"] >= 0 else "pill-bad"
lead_pill_txt = (
    f"↓ {summary['lead_saved_days']:.2f}d faster"
    if summary["lead_saved_days"] >= 0
    else f"↑ {abs(summary['lead_saved_days']):.2f}d slower"
)
prof_pill_cls = "pill-good" if summary["profit_delta"] >= 0 else "pill-bad"
co2_saved = summary["curr_co2_kg"] - summary["new_co2_kg"]
co2_pill_cls = "pill-good" if summary["co2_saved_pct"] >= 0 else "pill-bad"
co2_pill_txt = (
    f"↓ {summary['co2_saved_pct']:.1f}% lower"
    if summary["co2_saved_pct"] >= 0
    else f"↑ {abs(summary['co2_saved_pct']):.1f}% higher"
)

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card" style="border-top-color:{T['primary']};">
            <div class="kpi-label">Avg Distance</div>
            <div class="kpi-value">{summary['new_avg_distance']:,.0f} mi</div>
            <span class="kpi-pill {dist_pill_cls}">{dist_pill_txt}</span>
        </div>
        <div class="kpi-card" style="border-top-color:{T['secondary']};">
            <div class="kpi-label">Avg Lead Time</div>
            <div class="kpi-value">{summary['new_avg_lead']:.2f} days</div>
            <span class="kpi-pill {lead_pill_cls}">{lead_pill_txt}</span>
        </div>
        <div class="kpi-card" style="border-top-color:{T['accent']};">
            <div class="kpi-label">Net Profit</div>
            <div class="kpi-value">${summary['new_net_profit']:,.0f}</div>
            <span class="kpi-pill {prof_pill_cls}">{fmt_signed_usd(summary['profit_delta'])}</span>
        </div>
        <div class="kpi-card" style="border-top-color:{T['primary']};">
            <div class="kpi-label">CO₂ Saved</div>
            <div class="kpi-value">{co2_saved:,.0f} kg</div>
            <span class="kpi-pill {co2_pill_cls}">{co2_pill_txt}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

movers_n = int((recs_df["Action"] == "Reassign").sum())
miles_saved_tot = summary["curr_total_distance"] - summary["new_total_distance"]
crit_n = int((risk_df["Severity"] == "Critical").sum()) if not risk_df.empty else 0
max_load_share = float(factory_load["Recommended Share (%)"].max())
balance_score = max(0.0, min(100.0, (1.0 - max(0.0, max_load_share - 20.0) / 80.0) * 100.0))
margin_pct = max(0.0, min(100.0, summary["new_net_margin_pct"]))
route_eff = max(0.0, min(100.0, 50.0 + summary["distance_saved_pct"] * 1.6))
co2_eff = max(0.0, min(100.0, 50.0 + summary["co2_saved_pct"] * 1.6))

st.markdown(
    f"""
    <div class="pulse-card">
        <div style="font-size:0.86rem;color:{T['text']};">
            <strong>Network Pulse:</strong> Moving <b>{movers_n} SKU(s)</b> under a <b>{max_share_pct}%</b> plant cap
            eliminates <b>{miles_saved_tot:,.0f} miles</b> ({fmt_signed_usd(summary['profit_delta'])} profit, <b>{crit_n} critical alert</b>).
        </div>
        <div class="pulse-grid">
            <div>
                <div class="pulse-head"><span>Route Efficiency</span><strong>{route_eff:.0f}%</strong></div>
                <div class="bar-track"><div class="bar-fill" style="width:{route_eff:.0f}%;background:{T['primary']};"></div></div>
            </div>
            <div>
                <div class="pulse-head"><span>Factory Balance</span><strong>{balance_score:.0f}%</strong></div>
                <div class="bar-track"><div class="bar-fill" style="width:{balance_score:.0f}%;background:{T['secondary']};"></div></div>
            </div>
            <div>
                <div class="pulse-head"><span>Net Margin</span><strong>{margin_pct:.1f}%</strong></div>
                <div class="bar-track"><div class="bar-fill" style="width:{margin_pct:.0f}%;background:{T['accent']};"></div></div>
            </div>
            <div>
                <div class="pulse-head"><span>Carbon Progress</span><strong>{co2_eff:.0f}%</strong></div>
                <div class="bar-track"><div class="bar-fill" style="width:{co2_eff:.0f}%;background:#34D399;"></div></div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_sim, tab_whatif, tab_recs, tab_risk, tab_model = st.tabs(
    [
        "Factory Simulator",
        "Network Deck",
        "Recommendations",
        f"Risk Radar ({len(risk_df)})",
        "Model & Notes",
    ]
)

with tab_sim:
    prod_rows = scored_matrix[scored_matrix["Product Name"] == selected_product].copy()
    rec_row = recs_df[recs_df["Product Name"] == selected_product].iloc[0]
    curr_factory = rec_row["Current Factory"]
    rec_factory = rec_row["Recommended Factory"]
    prod_rows["Is Recommended"] = prod_rows["Candidate Factory"] == rec_factory

    is_hold = curr_factory == rec_factory
    action_label = "Hold Current" if is_hold else "Recommended Move"
    action_color = T["secondary"] if is_hold else T["primary"]
    action_bg = "rgba(56,189,248,0.15)" if is_hold else "rgba(16,185,129,0.15)"
    dist_saved = float(rec_row["Distance Saved Miles"])
    lead_saved = float(rec_row["Lead Time Saved Days"])
    profit_chg = float(rec_row["Profit Delta"])

    st.markdown(
        f"""
        <div style="background:{T['card']};border:1px solid {T['border']};border-left:4px solid {action_color};border-radius:12px;padding:0.9rem 1.05rem;margin-bottom:0.85rem;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.65rem;">
                <span style="font-size:0.98rem;font-weight:750;color:{T['text']};">{selected_product}</span>
                <span style="font-size:0.71rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;padding:3px 9px;border-radius:999px;background:{action_bg};color:{action_color};border:1px solid {action_color};">{action_label}</span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:0.7rem;">
                <div>
                    <div style="font-size:0.7rem;color:{T['muted']};text-transform:uppercase;letter-spacing:0.04em;">Factory Route</div>
                    <div style="font-size:0.88rem;font-weight:700;color:{T['text']};">{curr_factory if is_hold else f"{curr_factory} → {rec_factory}"}</div>
                </div>
                <div>
                    <div style="font-size:0.7rem;color:{T['muted']};text-transform:uppercase;letter-spacing:0.04em;">Orders</div>
                    <div style="font-size:0.92rem;font-weight:700;color:{T['text']};">{int(rec_row["Orders"]):,}</div>
                </div>
                <div>
                    <div style="font-size:0.7rem;color:{T['muted']};text-transform:uppercase;letter-spacing:0.04em;">Distance</div>
                    <div style="font-size:0.92rem;font-weight:700;color:{T['primary'] if dist_saved >= 0 else T['danger']};">{f"-{dist_saved:,.0f} mi/order" if dist_saved >= 0 else f"+{abs(dist_saved):,.0f} mi/order"}</div>
                </div>
                <div>
                    <div style="font-size:0.7rem;color:{T['muted']};text-transform:uppercase;letter-spacing:0.04em;">Lead Time</div>
                    <div style="font-size:0.92rem;font-weight:700;color:{T['primary'] if lead_saved >= 0 else T['danger']};">{f"-{lead_saved:.2f} days" if lead_saved >= 0 else f"+{abs(lead_saved):.2f} days"}</div>
                </div>
                <div>
                    <div style="font-size:0.7rem;color:{T['muted']};text-transform:uppercase;letter-spacing:0.04em;">Net Profit</div>
                    <div style="font-size:0.92rem;font-weight:700;color:{T['primary'] if profit_chg >= 0 else T['danger']};">{fmt_signed_usd(profit_chg)}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="legend-pills">'
        f'<span><span class="dot" style="background:{T["primary"]};"></span>Recommended</span>'
        f'<span><span class="dot" style="background:{T["accent"]};"></span>Current</span>'
        f'<span><span class="dot" style="background:#334155;"></span>Other Options</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.plotly_chart(
            chart_factory_simulator_comparison(prod_rows, "Avg Distance Miles", "Distance (mi)", "Miles", theme=T),
            width="stretch",
            config={"displayModeBar": False},
        )
    with c2:
        st.plotly_chart(
            chart_factory_simulator_comparison(prod_rows, "Predicted Lead Time Days", "Lead Time (d)", "Days", theme=T),
            width="stretch",
            config={"displayModeBar": False},
        )
    with c3:
        st.plotly_chart(
            chart_factory_simulator_comparison(prod_rows, "Net Profit", "Net Profit ($)", "Net Profit ($)", theme=T),
            width="stretch",
            config={"displayModeBar": False},
        )

    display_sim = prod_rows[
        [
            "Candidate Factory",
            "Is Current",
            "Is Recommended",
            "Avg Distance Miles",
            "Predicted Lead Time Days",
            "Est Freight Cost",
            "Net Profit",
            "Net Margin Pct",
            "Composite Score",
        ]
    ].sort_values("Composite Score", ascending=False)
    display_sim = display_sim.rename(columns={"Candidate Factory": "Factory"})
    display_sim["Status"] = np.where(
        display_sim["Is Recommended"] & display_sim["Is Current"],
        "Current & Best",
        np.where(
            display_sim["Is Recommended"],
            "Recommended",
            np.where(display_sim["Is Current"], "Current", "Alternative"),
        ),
    )
    st.dataframe(
        display_sim[
            [
                "Factory",
                "Status",
                "Avg Distance Miles",
                "Predicted Lead Time Days",
                "Est Freight Cost",
                "Net Profit",
                "Net Margin Pct",
                "Composite Score",
            ]
        ].style.format(
            {
                "Avg Distance Miles": "{:,.0f}",
                "Predicted Lead Time Days": "{:.2f}",
                "Est Freight Cost": "${:,.2f}",
                "Net Profit": "${:,.2f}",
                "Net Margin Pct": "{:.1f}%",
                "Composite Score": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    with st.expander("Test a manual factory override"):
        override_factory = st.selectbox("Hypothetical factory", FACTORY_NAMES, index=FACTORY_NAMES.index(rec_factory))
        ov_row = prod_rows[prod_rows["Candidate Factory"] == override_factory].iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Avg Distance", f"{ov_row['Avg Distance Miles']:,.0f} mi", f"{-ov_row['Distance Saved Miles']:+,.0f} mi")
        m2.metric("Lead Time", f"{ov_row['Predicted Lead Time Days']:.2f} d", f"{-ov_row['Lead Time Saved Days']:+.2f} d", delta_color="inverse")
        m3.metric("Net Profit", f"${ov_row['Net Profit']:,.2f}", fmt_signed_usd(ov_row["Profit Delta"]))
        m4.metric("Net Margin", f"{ov_row['Net Margin Pct']:.1f}%")

with tab_whatif:
    cards_html = []
    for _, r in factory_load.iterrows():
        fname = r["Factory"]
        hub = FACTORIES[fname]["hub"]
        new_s = float(r["Recommended Share (%)"])
        old_s = float(r["Current Share (%)"])
        bar_col = T["danger"] if new_s >= 60 else T["primary"] if new_s >= 15 else T["secondary"]
        cards_html.append(
            f'<div class="fac-card">'
            f'<div class="fac-name">{fname}</div>'
            f'<div class="fac-hub">{hub}</div>'
            f'<div class="fac-share" style="color:{bar_col};">{new_s:.1f}%</div>'
            f'<div class="fac-delta">from {old_s:.1f}% ({int(r["Order Change"]):+,} orders)</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{min(100.0, new_s):.0f}%;background:{bar_col};"></div></div>'
            f'</div>'
        )
    st.markdown(f'<div class="deck-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.plotly_chart(chart_regional_lead_comparison(regional_comp, theme=T), width="stretch", config={"displayModeBar": False})
    with right:
        st.plotly_chart(chart_regional_distance_comparison(regional_comp, theme=T), width="stretch", config={"displayModeBar": False})

    left2, right2 = st.columns(2)
    with left2:
        st.plotly_chart(chart_factory_load_balance(factory_load, theme=T), width="stretch", config={"displayModeBar": False})
    with right2:
        st.plotly_chart(chart_lead_time_distribution(sim_df, theme=T), width="stretch", config={"displayModeBar": False})

    st.plotly_chart(chart_product_factory_heatmap(scored_matrix, theme=T), width="stretch", config={"displayModeBar": False})

    state_summary = filtered_df.groupby("State/Province", as_index=False).agg(
        Orders=("Row ID", "count"),
        Lat=("Customer Lat", "first"),
        Lon=("Customer Lon", "first"),
        AvgDist=("Distance Miles", "mean"),
    )
    st.plotly_chart(chart_network_map(factories_df, state_summary, factory_load, theme=T), width="stretch", config={"displayModeBar": False})

with tab_recs:
    keep_count = int((recs_df["Action"] == "Keep").sum())
    st.markdown(
        f'<div class="callout"><b>{movers_n} move(s)</b> recommended · <b>{keep_count} kept</b> · '
        f'max <b>{max_share_pct}%</b> share per plant.</div>',
        unsafe_allow_html=True,
    )

    st.plotly_chart(chart_impact_bubble(recs_df, theme=T), width="stretch", config={"displayModeBar": False})

    col_a, col_b = st.columns([1.15, 1.0])
    with col_a:
        st.plotly_chart(chart_recommendation_gains(recs_df, theme=T), width="stretch", config={"displayModeBar": False})
    with col_b:
        pareto_df = run_pareto_sweep(
            filtered_df, base_matrix, model=model, steps=11, max_factory_share=max_factory_share
        )
        st.plotly_chart(chart_pareto_tradeoff(pareto_df, speed_weight, theme=T), width="stretch", config={"displayModeBar": False})

    show_only_moves = st.checkbox("Show only recommended moves", value=False)
    table_df = recs_df[recs_df["Action"] == "Reassign"].copy() if show_only_moves else recs_df.copy()
    cols = [
        "Rank",
        "Action",
        "Product Name",
        "Division",
        "Orders",
        "Current Factory",
        "Recommended Factory",
        "Distance Saved Miles",
        "Lead Time Saved Days",
        "Profit Delta",
        "CO2 Saved kg",
    ]
    st.dataframe(
        table_df[cols].style.format(
            {
                "Orders": "{:,}",
                "Distance Saved Miles": "{:+,.0f} mi",
                "Lead Time Saved Days": "{:+.2f} d",
                "Profit Delta": "${:+,.2f}",
                "CO2 Saved kg": "{:+,.1f} kg",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    csv_bytes = recs_df[cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Action Plan (CSV)",
        data=csv_bytes,
        file_name="nassau_candy_recommendations.csv",
        mime="text/csv",
    )

with tab_risk:
    if risk_df.empty:
        st.success("No major risks or profit-erosion warnings detected under the current settings.")
    else:
        warn_n = int((risk_df["Severity"] == "Warning").sum())
        info_n = int((risk_df["Severity"] == "Info").sum())

        r1, r2, r3 = st.columns(3)
        r1.metric("Critical", crit_n)
        r2.metric("Warnings", warn_n)
        r3.metric("Info", info_n)

        sev_filter = st.multiselect("Filter severity", ["Critical", "Warning", "Info"], default=["Critical", "Warning", "Info"])
        filtered_alerts = risk_df[risk_df["Severity"].isin(sev_filter)]

        for _, a in filtered_alerts.iterrows():
            sev = a["Severity"].lower()
            st.markdown(
                f'<div class="alert-card alert-{sev}">'
                f'<span class="badge badge-{sev}">{a["Severity"]}</span>'
                f'<strong>{a["Category"]} · {a["Item"]}</strong>'
                f'<span style="float:right;font-weight:600;color:{T["text"]};">{a["Impact"]}</span>'
                f'<div style="margin-top:0.32rem;color:{T["muted"]};font-size:0.9rem;">{a["Message"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

with tab_model:
    st.subheader("Predictive Model Performance")
    m_rows = [
        {
            "Model": name + (" (Selected)" if name == model_metrics["best_model"] else ""),
            "Test MAE (Days)": vals["mae"],
            "Test RMSE (Days)": vals["rmse"],
            "R² Score": vals["r2"],
        }
        for name, vals in model_metrics["models"].items()
    ]
    st.dataframe(
        pd.DataFrame(m_rows).style.format(
            {"Test MAE (Days)": "{:.4f}", "Test RMSE (Days)": "{:.4f}", "R² Score": "{:.4f}"}
        ),
        width="stretch",
        hide_index=True,
    )

    if model_metrics.get("feature_importance_rf"):
        st.plotly_chart(chart_feature_importance(model_metrics["feature_importance_rf"], theme=T), width="stretch", config={"displayModeBar": False})

    st.subheader("Data & Modeling Assumptions")
    st.markdown(
        f"""
        - **Ship-date alignment:** Raw CSV ship dates are offset forward by exactly 2,000 days relative to the `Order ID` year. Lead time is recovered cleanly before modeling (`Same Day`: 0–1 days, `Standard Class`: 3–11 days).
        - **Customer locations:** Distances are great-circle (Haversine) miles from each factory to the customer's state/province centroid across 59 US states and Canadian provinces.
        - **Counterfactual lead time:** Because historical `Distance Miles` has near-zero correlation with lead time (`r = {model_metrics['distance_lead_corr']}`), cross-factory simulations combine the trained ML model with a transparent transit-time delta by ship mode (`Standard`: 450 mi/day, `Second`: 650 mi/day, `First`: 900 mi/day, `Same Day`: 1,400 mi/day).
        - **Freight & emissions estimates:** Freight is estimated at **${BASE_FREIGHT_RATE_PER_UNIT_MILE:.5f} per unit-mile** (scaled by ship mode), and CO₂ uses **{CO2_KG_PER_TON_MILE} kg/ton-mile** with **{EST_UNIT_WEIGHT_LBS} lb/unit** average parcel weight.
        """
    )
