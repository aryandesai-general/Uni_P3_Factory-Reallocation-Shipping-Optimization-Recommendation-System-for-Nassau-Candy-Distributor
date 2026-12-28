import plotly.graph_objects as go
import pandas as pd

from src.themes import THEME


def _t(theme=None):
    return theme if theme is not None else THEME


def _style_fig(fig: go.Figure, title: str, theme=None, height: int = 355, has_legend: bool = False) -> go.Figure:
    t = _t(theme)
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color=t["text"]),
            x=0.015,
            y=0.955,
            yanchor="top",
        ),
        height=height,
        margin=dict(l=14, r=16, t=72 if has_legend else 48, b=34),
        paper_bgcolor=t["card"],
        plot_bgcolor=t["card"],
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color=t["text"]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            font=dict(size=11, color=t["muted"]),
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor=t["grid"], tickfont=dict(color=t["muted"]), automargin=True)
    fig.update_yaxes(gridcolor=t["grid"], zerolinecolor=t["grid"], tickfont=dict(color=t["muted"]), automargin=True)
    return fig


def chart_factory_simulator_comparison(product_rows: pd.DataFrame, metric_col: str, title: str, y_label: str, theme=None) -> go.Figure:
    t = _t(theme)
    df = product_rows.sort_values(metric_col, ascending=(metric_col != "Net Profit")).copy()
    colors = []
    for _, r in df.iterrows():
        if r["Is Recommended"]:
            colors.append(t["primary"])
        elif r["Is Current"]:
            colors.append(t["accent"])
        else:
            colors.append("#334155")

    short_labels = [
        f.replace("The Other Factory", "Other")
        .replace("Wicked Choccy's", "Wicked")
        .replace("Lot's O' Nuts", "Lot's O'")
        .replace("Secret Factory", "Secret")
        .replace("Sugar Shack", "Sugar")
        for f in df["Candidate Factory"]
    ]
    fig = go.Figure(
        go.Bar(
            x=short_labels,
            y=df[metric_col],
            customdata=df["Candidate Factory"],
            marker_color=colors,
            marker_line_width=0,
            text=[
                f"${v:,.0f}" if "Profit" in metric_col else f"{v:,.0f}" if "Distance" in metric_col else f"{v:.2f}"
                for v in df[metric_col]
            ],
            textposition="outside",
            textfont=dict(color=t["text"], size=10.5),
            hovertemplate="<b>%{customdata}</b><br>" + y_label + ": %{y:,.2f}<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="", range=[0, max(df[metric_col].max(), 1) * 1.28])
    fig.update_xaxes(tickangle=-25, tickfont=dict(size=10))
    return _style_fig(fig, title, theme=t, height=280, has_legend=False)


def chart_regional_lead_comparison(regional_comp: pd.DataFrame, theme=None) -> go.Figure:
    t = _t(theme)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Current",
            x=regional_comp["Region"],
            y=regional_comp["Current_Lead"],
            marker_color=t["current"],
            text=[f"{v:.2f}d" for v in regional_comp["Current_Lead"]],
            textposition="outside",
            textfont=dict(color=t["muted"]),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Recommended",
            x=regional_comp["Region"],
            y=regional_comp["Recommended_Lead"],
            marker_color=t["primary"],
            text=[f"{v:.2f}d" for v in regional_comp["Recommended_Lead"]],
            textposition="outside",
            textfont=dict(color=t["text"]),
        )
    )
    fig.update_layout(barmode="group")
    max_y = max(regional_comp["Current_Lead"].max(), regional_comp["Recommended_Lead"].max())
    fig.update_yaxes(title_text="Days", range=[0, max_y * 1.26])
    return _style_fig(fig, "Regional Lead Time", theme=t, height=340, has_legend=True)


def chart_regional_distance_comparison(regional_comp: pd.DataFrame, theme=None) -> go.Figure:
    t = _t(theme)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Current",
            x=regional_comp["Region"],
            y=regional_comp["Current_Distance"],
            marker_color=t["current"],
            text=[f"{v:,.0f}" for v in regional_comp["Current_Distance"]],
            textposition="outside",
            textfont=dict(color=t["muted"]),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Recommended",
            x=regional_comp["Region"],
            y=regional_comp["Recommended_Distance"],
            marker_color=t["secondary"],
            text=[f"{v:,.0f}" for v in regional_comp["Recommended_Distance"]],
            textposition="outside",
            textfont=dict(color=t["text"]),
        )
    )
    fig.update_layout(barmode="group")
    max_y = max(regional_comp["Current_Distance"].max(), regional_comp["Recommended_Distance"].max())
    fig.update_yaxes(title_text="Miles", range=[0, max_y * 1.26])
    return _style_fig(fig, "Regional Distance (mi)", theme=t, height=340, has_legend=True)


def chart_factory_load_balance(factory_load: pd.DataFrame, theme=None) -> go.Figure:
    t = _t(theme)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Current %",
            x=factory_load["Factory"],
            y=factory_load["Current Share (%)"],
            marker_color=t["current"],
            text=[f"{v:.0f}%" for v in factory_load["Current Share (%)"]],
            textposition="outside",
            textfont=dict(color=t["muted"]),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Recommended %",
            x=factory_load["Factory"],
            y=factory_load["Recommended Share (%)"],
            marker_color=t["accent"],
            text=[f"{v:.0f}%" for v in factory_load["Recommended Share (%)"]],
            textposition="outside",
            textfont=dict(color=t["text"]),
        )
    )
    fig.update_layout(barmode="group")
    max_val = factory_load[["Current Share (%)", "Recommended Share (%)"]].values.max()
    fig.update_yaxes(title_text="Share (%)", range=[0, max(70, max_val * 1.26)])
    fig.update_xaxes(tickangle=-20)
    return _style_fig(fig, "Order Share by Factory", theme=t, height=340, has_legend=True)


def chart_lead_time_distribution(sim: pd.DataFrame, theme=None) -> go.Figure:
    t = _t(theme)
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=sim["Lead Time Days"],
            name="Current",
            marker_color=t["accent"],
            opacity=0.52,
            nbinsx=20,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=sim["Assigned Lead Time Days"],
            name="Recommended",
            marker_color=t["primary"],
            opacity=0.7,
            nbinsx=20,
        )
    )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Lead Time (Days)")
    fig.update_yaxes(title_text="Orders")
    return _style_fig(fig, "Lead-Time Distribution Shift", theme=t, height=340, has_legend=True)


def chart_product_factory_heatmap(scored_matrix: pd.DataFrame, theme=None) -> go.Figure:
    t = _t(theme)
    pivot = scored_matrix.pivot(
        index="Product Name", columns="Candidate Factory", values="Avg Distance Miles"
    )
    fig = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=list(pivot.columns),
            y=list(pivot.index),
            colorscale=t["heatmap"],
            text=[[f"{v:,.0f} mi" for v in row] for row in pivot.values],
            texttemplate="%{text}",
            textfont=dict(size=10, color="#F8FAFC"),
            colorbar=dict(title="Miles", thickness=12, tickfont=dict(color=t["muted"])),
            hovertemplate="<b>%{y}</b><br>%{x}: %{z:,.0f} mi<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="Distance Matrix: Closest (Emerald) vs Farthest (Violet)",
            font=dict(size=14, color=t["text"]),
            x=0.015,
        ),
        height=max(410, len(pivot) * 28 + 100),
        margin=dict(l=14, r=16, t=50, b=34),
        paper_bgcolor=t["card"],
        plot_bgcolor=t["card"],
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color=t["text"]),
    )
    fig.update_xaxes(tickfont=dict(color=t["muted"]), automargin=True)
    fig.update_yaxes(tickfont=dict(color=t["muted"]), automargin=True)
    return fig


def chart_impact_bubble(recs: pd.DataFrame, theme=None) -> go.Figure:
    t = _t(theme)
    movers = recs[recs["Action"] == "Reassign"].copy()
    if movers.empty:
        return _style_fig(go.Figure(), "No Reassignments to Plot", theme=t, height=300)

    fig = go.Figure()
    for division, grp in movers.groupby("Division"):
        labels = [
            p.replace("Wonka Bar -", "").strip() if o >= 100 else ""
            for p, o in zip(grp["Product Name"], grp["Orders"])
        ]
        fig.add_trace(
            go.Scatter(
                x=grp["Distance Saved Miles"],
                y=grp["Profit Delta"],
                customdata=grp["Product Name"],
                mode="markers+text",
                name=division,
                text=labels,
                textposition="top center",
                textfont=dict(size=9.5, color=t["text"]),
                marker=dict(
                    size=grp["Orders"].clip(lower=15).pow(0.45) * 1.6,
                    color=t["divisions"].get(division, t["primary"]),
                    opacity=0.88,
                    line=dict(width=1.4, color="#0B1222"),
                ),
                hovertemplate=(
                    "<b>%{customdata}</b><br>"
                    "Distance saved: %{x:,.0f} mi/order<br>"
                    "Net profit gain: $%{y:,.2f}<extra></extra>"
                ),
            )
        )
    fig.update_xaxes(title_text="Distance Saved per Order (Miles)")
    fig.update_yaxes(title_text="Net Profit Gain ($)")
    return _style_fig(fig, "Quick-Win Priority Map (Top SKUs Labeled)", theme=t, height=375, has_legend=True)


def chart_recommendation_gains(recs: pd.DataFrame, theme=None) -> go.Figure:
    t = _t(theme)
    movers = recs[recs["Action"] == "Reassign"].copy()
    if movers.empty:
        return _style_fig(go.Figure(), "No Reassignments Needed", theme=t, height=280)

    movers = movers.sort_values("Profit Delta", ascending=True)
    short_names = [
        p.replace("Wonka Bar -", "WB: ").replace("  ", " ").strip()
        for p in movers["Product Name"]
    ]
    fig = go.Figure(
        go.Bar(
            y=short_names,
            x=movers["Profit Delta"],
            customdata=movers["Product Name"],
            orientation="h",
            marker_color=[t["primary"] if v >= 0 else t["danger"] for v in movers["Profit Delta"]],
            text=[f"${v:,.0f}" for v in movers["Profit Delta"]],
            textposition="outside",
            textfont=dict(color=t["text"], size=10),
            hovertemplate="<b>%{customdata}</b><br>Profit Change: $%{x:,.2f}<extra></extra>",
        )
    )
    xmax = max(movers["Profit Delta"].max(), 100) * 1.48
    xmin = min(movers["Profit Delta"].min(), 0) * 1.2
    fig.update_xaxes(title_text="Net Profit Gain ($)", range=[xmin, xmax])
    return _style_fig(fig, "Profit Impact per Reassignment", theme=t, height=max(320, len(movers) * 30 + 90), has_legend=False)


def chart_pareto_tradeoff(pareto_df: pd.DataFrame, active_weight: float, theme=None) -> go.Figure:
    t = _t(theme)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pareto_df["Avg Lead Time (Days)"],
            y=pareto_df["Net Profit ($)"],
            mode="lines+markers+text",
            marker=dict(size=9.5, color=t["secondary"]),
            line=dict(color=t["secondary"], width=2.2),
            text=[f"{w:.1f}" for w in pareto_df["Speed Weight"]],
            textposition="top center",
            textfont=dict(color=t["muted"], size=9.5),
            name="Weight",
            hovertemplate=(
                "Speed weight: %{text}<br>"
                "Avg lead time: %{x:.2f} days<br>"
                "Net profit: $%{y:,.0f}<extra></extra>"
            ),
        )
    )
    nearest_idx = (pareto_df["Speed Weight"] - active_weight).abs().idxmin()
    pt = pareto_df.loc[nearest_idx]
    fig.add_trace(
        go.Scatter(
            x=[pt["Avg Lead Time (Days)"]],
            y=[pt["Net Profit ($)"]],
            mode="markers",
            marker=dict(size=16, color=t["primary"], symbol="star"),
            name="Active",
        )
    )
    fig.update_xaxes(title_text="Lead Time (d)")
    fig.update_yaxes(title_text="Net Profit ($)")
    return _style_fig(fig, "Speed vs Profit Frontier", theme=t, height=355, has_legend=True)


def chart_network_map(factories_df: pd.DataFrame, state_summary: pd.DataFrame, factory_load: pd.DataFrame, theme=None) -> go.Figure:
    t = _t(theme)
    fload = factories_df.merge(factory_load, on="Factory", how="left").fillna(0)
    fig = go.Figure()

    fig.add_trace(
        go.Scattergeo(
            lon=state_summary["Lon"],
            lat=state_summary["Lat"],
            text=state_summary.apply(
                lambda r: f"{r['State/Province']}<br>Orders: {int(r['Orders']):,}<br>Avg dist: {r['AvgDist']:,.0f} mi",
                axis=1,
            ),
            hoverinfo="text",
            marker=dict(
                size=state_summary["Orders"].clip(lower=10).pow(0.45) * 1.45,
                color=state_summary["AvgDist"],
                colorscale=t["map_scale"],
                colorbar=dict(title="Miles", thickness=12, len=0.7, tickfont=dict(color=t["muted"])),
                opacity=0.85,
                line=dict(width=0.6, color="#0B1222"),
            ),
            name="Customer states",
        )
    )

    fig.add_trace(
        go.Scattergeo(
            lon=fload["Longitude"],
            lat=fload["Latitude"],
            text=fload.apply(
                lambda r: f"<b>{r['Factory']}</b><br>{r['Hub']}<br>Current: {r['Current Share (%)']:.1f}%<br>Recommended: {r['Recommended Share (%)']:.1f}%",
                axis=1,
            ),
            hoverinfo="text",
            mode="markers+text",
            textposition="top center",
            textfont=dict(color=t["text"], size=10.5),
            marker=dict(
                size=16,
                color=t["primary"],
                symbol="diamond",
                line=dict(width=1.8, color="#05080F"),
            ),
            name="Factories",
        )
    )

    fig.update_layout(
        title=dict(text="North America Network Footprint", font=dict(size=14, color=t["text"]), x=0.015),
        geo=dict(
            scope="north america",
            projection_type="azimuthal equal area",
            bgcolor=t["card"],
            showland=True,
            landcolor="#172133",
            showcountries=True,
            countrycolor="#334155",
            showsubunits=True,
            subunitcolor="#243248",
            lataxis=dict(range=[23, 57]),
            lonaxis=dict(range=[-130, -56]),
        ),
        paper_bgcolor=t["card"],
        height=420,
        margin=dict(l=0, r=0, t=44, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01, font=dict(color=t["muted"])),
    )
    return fig


def chart_feature_importance(imp_list: list, theme=None) -> go.Figure:
    t = _t(theme)
    imp_df = pd.DataFrame(imp_list).sort_values("importance", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=imp_df["importance"],
            y=imp_df["feature"],
            orientation="h",
            marker_color=t["primary"],
            text=[f"{v:.1f}%" for v in imp_df["importance"]],
            textposition="outside",
            textfont=dict(color=t["text"]),
        )
    )
    fig.update_xaxes(title_text="Relative Importance (%)", range=[0, imp_df["importance"].max() * 1.18])
    return _style_fig(fig, "Historical Lead-Time Drivers", theme=t, height=300, has_legend=False)
