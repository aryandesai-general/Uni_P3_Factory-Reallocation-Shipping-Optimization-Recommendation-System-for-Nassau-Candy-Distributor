# Nassau Candy Logistics Command

A clean, end-to-end decision-support project that replaces static factory–product rules with **predictive lead-time modeling**, **priority-weighted optimization**, **scenario simulation**, and **automated risk alerts**.

## Project Structure

```text
nassau-candy-optimization/
├── app.py                                      # Live Streamlit dashboard (dark Emerald/Cyan/Violet)
├── requirements.txt                            # Python dependencies
├── .streamlit/
│   └── config.toml                             # Native dark Streamlit theme configuration
├── data/
│   ├── raw/
│   │   └── Nassau Candy Distributor.csv        # Original dataset (10,194 order lines)
│   └── processed/
│       ├── orders_enriched.csv                 # Cleaned orders with lead time, distance & margin
│       ├── factory_product_matrix.csv          # All 15 SKU × 5 factory evaluations
│       └── recommendations_default.csv         # Default ranked assignment table
├── models/
│   ├── lead_time_model.joblib                  # Saved Random Forest model
│   └── model_metrics.json                      # Validation metrics & feature importance
├── src/
│   ├── reference_data.py                       # Factory coords, SKU map, centroids & constants
│   ├── data_loader.py                          # Cleaning, lead-time recovery, Haversine & freight
│   ├── models.py                               # Model training, evaluation & scenario prediction
│   ├── optimizer.py                            # Scoring, capacity-capped assignment & Pareto sweep
│   ├── risk.py                                 # Profit erosion, overload & confidence alerts
│   ├── themes.py                               # Locked dark palette configuration
│   └── charts.py                               # Interactive Plotly chart builders
├── scripts/
│   └── run_pipeline.py                         # Rebuilds data, models, tables & 6 PNG figures
├── outputs/
│   ├── figures/                                # 6 publication-ready PNG charts for paper
│   └── tables/                                 # Exported CSV summaries, scenarios & risk alerts
└── deliverables/
    ├── research_paper/
    │   └── research_paper.md                   # Detailed, easy-to-explain research paper
    └── executive_summary/
        └── executive_summary.md                # Government stakeholder brief
```

## Quick Start

```bash
pip install -r requirements.txt
python3 scripts/run_pipeline.py
streamlit run app.py
```

## Dashboard Features (`app.py`)

- **Command Controls (Sidebar):** One-click **Quick Decision Mode** presets (`Balanced`, `Max Profit`, `Fastest`, `No Cap`), **Regions**, **Ship Modes**, **Product Focus**, **Speed vs Profit Priority** slider, and **Max Share per Factory (%)** cap.
- **Network Pulse Strip:** Live 4-bar snapshot tracking Route Efficiency, Factory Balance, Net Margin, and Carbon Progress.
- **5 Dashboard Tabs:**
  1. **Factory Simulator** — Predicted distance, lead time, profit & manual override across all 5 factories.
  2. **Network Deck** — 5-factory status cards, regional lead-time/distance charts, load balance, distribution shift, Distance Matrix heatmap, and North America footprint map.
  3. **Recommendations** — Quick-Win Priority Map, profit-impact chart, Speed vs Profit frontier, ranked table, and CSV export.
  4. **Risk Radar** — Severity-filtered profit erosion, overload, compatibility, low-sample, and regional trade-off alerts.
  5. **Model & Notes** — Model comparison table, feature importance chart, and key data assumptions.

## Deliverables

- **Research Paper:** `deliverables/research_paper/research_paper.md`
- **Live Dashboard:** `app.py`
- **Executive Summary (Government Stakeholders):** `deliverables/executive_summary/executive_summary.md`
