# Optimizing Factory–Product Allocation for Nassau Candy Distributor
## A Predictive Modeling, Simulation, and Risk-Aware Decision System

---

## Abstract

Nassau Candy Distributor currently assigns its 15 products to 5 North American factories using static, legacy rules that have not adapted to where customers actually live. Analyzing **10,194 historical orders** across 59 U.S. states and Canadian provinces reveals a striking imbalance: two coastal factories (`Lot's O' Nuts` in Arizona and `Wicked Choccy's` in Georgia) handle **96.6%** of all orders, while three central hubs operate at just **3.4%** combined. As a result, shipments travel **1,240 miles on average**, with Atlantic customers paying the heaviest distance penalty (**1,458 miles**).

This paper presents a complete, end-to-end decision-support system built around three connected parts: (1) a **predictive lead-time model** (Random Forest, test MAE = **0.777 days**, R² = **0.695**), (2) a **priority-weighted optimization engine** that balances delivery speed against net profit under optional factory capacity caps, and (3) an **automated risk-screening layer** delivered through a live interactive Streamlit application (**Nassau Candy Logistics Command**).

Under a practical, capacity-balanced single-factory plan (45% maximum share per plant), average shipping distance drops **21.3%** (1,240 → 976 miles, cutting **2.69 million shipping miles**), average lead time improves by **0.46 days** (−11.5%), projected net profit rises **+$5,125 (+7.4%)**, and estimated freight CO₂ emissions fall **21.4%**. Benchmarking a longer-term regional dual-sourcing strategy shows up to **58.5% shorter routes** and **+$14,145** in net profit while keeping all five factories active.

---

## 1. Introduction & Problem Statement

In growing distribution networks, static product-to-factory rules quietly become expensive. Every time a chocolate bar is shipped from Arizona to Maine—even though a central plant sits in Illinois/Iowa—the company pays extra freight, takes longer to deliver, burns more fuel, and erodes profit margin without seeing the opportunity cost.

Nassau Candy Distributor faced three operational pain points:
1. **Suboptimal shipping distances:** Products are locked to legacy factories rather than matched to customer geography.
2. **Regional delivery disparities:** Customers on the East Coast endure much longer shipping lanes than customers in the Midwest.
3. **Margin erosion with zero visibility:** No simulation tool existed to test reassignments, estimate profit or lead-time impacts before acting, or warn planners about risky moves.

**Objective of this project:** Build a simple, transparent, and actionable system that answers four everyday planning questions:
- *Which factory is actually best for each product?*
- *What happens to distance, lead time, profit, and CO₂ if we move it?*
- *Which moves deliver the biggest gains first?*
- *Which moves carry profit, overload, or data-confidence risks?*

---

## 2. Dataset, Factory Network & Data Audit

### 2.1 Source Data Snapshot
The historical dataset (`Nassau Candy Distributor.csv`) contains **10,194 order lines** (8,549 unique orders) with **zero missing values**:

| Metric | Value |
| :--- | ---: |
| Total order lines | 10,194 |
| Total units shipped | 38,654 |
| Total sales revenue | $141,783.63 |
| Total gross profit (`Sales − Cost`) | $93,442.80 |
| Geographic coverage | 59 states/provinces (9,994 U.S. · 200 Canada) |
| Regions | 4 (`Atlantic`, `Gulf`, `Interior`, `Pacific`) |
| Ship modes | 4 (`Standard Class`, `Second Class`, `First Class`, `Same Day`) |
| Divisions / Products | 3 divisions · 15 SKUs |

Every product carries a **fixed catalog unit price and unit manufacturing cost** (`std = 0.0`). This confirms that the dataset's `Gross Profit` column excludes outbound shipping cost—making distance-based freight estimation essential for realistic profitability analysis.

### 2.2 Factory Locations (Current Network)

| Factory | Latitude | Longitude | Geographic Hub | Assigned SKUs |
| :--- | ---: | ---: | :--- | ---: |
| Lot's O' Nuts | 32.881893 | −111.768036 | Southwest (AZ) | 3 |
| Wicked Choccy's | 32.076176 | −81.088371 | Southeast (GA) | 2 |
| Sugar Shack | 48.119140 | −96.181150 | Upper Midwest (MN) | 5 |
| Secret Factory | 41.446333 | −90.565487 | Midwest (IL/IA) | 3 |
| The Other Factory | 35.117500 | −89.971107 | Mid-South (TN) | 2 |

### 2.3 Important Data Audit Finding: Fixing the Ship-Date Shift
A close check of the raw CSV uncovered a systematic synthetic date shift: `Order Date` falls in **2024–2025**, whereas `Ship Date` falls in **2026–2030**, creating raw gaps of 904–1,642 days. Comparing against the four-digit year inside `Order ID` (`2021–2024`) revealed an exact forward shift of **+2,000 days** on `Ship Date`.

Subtracting that constant 2,000-day offset recovers clean, realistic delivery times that match real-world shipping tiers:

| Ship Mode | Orders | Share | Avg Lead Time (d) | Range (d) | Std Dev (d) |
| :--- | ---: | ---: | ---: | :---: | ---: |
| Same Day | 547 | 5.4% | 0.04 | 0–1 | 0.21 |
| First Class | 1,548 | 15.2% | 2.18 | 1–4 | 0.77 |
| Second Class | 1,979 | 19.4% | 3.24 | 1–5 | 1.19 |
| Standard Class | 6,120 | 60.0% | 5.00 | 3–11 | 1.02 |

The only orders above 7 days occur in remote locations (`Newfoundland and Labrador` at 11 days; `Washington` at 8 days), confirming the recovered timeline behaves naturally. Additionally, whitespace normalization safely handles exact SKU matching—most notably `Wonka Bar -Scrumdiddlyumptious`, which omits a space after the hyphen.

### 2.4 Clear, Honest Modeling Assumptions
Because real carrier invoices, street addresses, and plant capacity sheets are not included in the raw dataset, every estimate uses a simple, transparent proxy:
1. **Shipping distance:** Great-circle (**Haversine**) distance in miles from each factory's GPS coordinates to the centroid of the customer's state or province.
2. **Estimated freight cost:** `Distance × Units × $0.00040 × Ship Mode Multiplier` (`Standard`: 1.00×, `Second`: 1.35×, `First`: 1.75×, `Same Day`: 2.40×). Baseline implied freight is **$24,059.71** (**17.0% of sales**), leaving **$69,383.09** net profit (**48.9% net margin**).
3. **Estimated CO₂ emissions:** Calculated using an assumed parcel weight of **0.35 lb per unit** and a standard road-freight factor of **0.161 kg CO₂ per ton-mile**.

*Because all assumptions live in one file (`src/reference_data.py`), updating them with real carrier tariffs or plant weights instantly refreshes the entire pipeline and dashboard.*

---

## 3. Exploratory Data Analysis (What the Data Actually Shows)

### 3.1 Almost All Orders Flow Through Two Coastal Corners
![Factory Workload Balance](../../outputs/figures/fig1_factory_imbalance.png)

| Current Factory | Orders | Order Share | Units | Avg Distance (mi) | Avg Lead (d) | Gross Profit ($) | Est. Freight ($) | Net Profit ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lot's O' Nuts | 5,692 | 55.8% | 21,412 | 1,313 | 3.94 | $52,771.05 | $14,102.12 | $38,668.93 |
| Wicked Choccy's | 4,152 | 40.7% | 15,863 | 1,166 | 4.01 | $36,053.57 | $9,322.86 | $26,730.71 |
| Secret Factory | 217 | 2.1% | 884 | 870 | 3.71 | $4,344.70 | $384.50 | $3,960.20 |
| The Other Factory | 100 | 1.0% | 388 | 1,000 | 3.69 | $152.25 | $195.27 | **−$43.02** |
| Sugar Shack | 33 | 0.3% | 107 | 1,099 | 4.36 | $121.23 | $54.95 | $66.28 |

**Plain-English takeaway:** All five Chocolate bars sit in Arizona (`Lot's O' Nuts`) and Georgia (`Wicked Choccy's`). Because Chocolate makes up **96.6%** of all orders, those two corner plants carry almost the entire company—while the centrally located `Secret Factory` (IL/IA) sits at only **2.1%** share despite having the **shortest average route (870 miles)**. Even more surprisingly, `The Other Factory` (TN) actually loses money after estimated freight (**−$43.02**) because **Kazookles** has a razor-thin 7.69% gross margin.

### 3.2 Regional Disparity: Same Prices, Very Different Net Margins
![North America Network Footprint](../../outputs/figures/fig6_north_america_network.png)

| Region | Orders | Units | Avg Distance (mi) | Avg Lead (d) | Gross Margin | Net Margin | Est. Freight ($) | Est. CO₂ (kg) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Atlantic | 2,986 | 11,159 | **1,458** | 3.91 | 66.2% | **45.2%** | $8,220.58 | 459.5 |
| Pacific | 3,253 | 12,466 | 1,272 | 3.94 | 66.6% | 48.1% | $8,039.12 | 452.7 |
| Gulf | 1,620 | 6,209 | 1,090 | 3.96 | 66.4% | 50.7% | $3,358.05 | 189.0 |
| Interior | 2,335 | 8,820 | **1,021** | 4.05 | 66.9% | **52.3%** | $4,441.96 | 254.3 |

Gross margin is nearly identical in every region (~66.2%–66.9%). Yet **net margin drops by 7.1 percentage points** in the Atlantic region purely because freight routes are **43% longer** than in the Interior.

### 3.3 Full 15-Product Baseline Snapshot

| Division | Product Name | Current Factory | Orders | Units | Gross Margin | Avg Dist (mi) | Est. Freight ($) | Net Profit ($) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chocolate | Wonka Bar - Milk Chocolate | Wicked Choccy's | 2,137 | 8,267 | 64.9% | 1,158 | $4,783.80 | $12,659.57 |
| Chocolate | Wonka Bar -Scrumdiddlyumptious | Lot's O' Nuts | 2,064 | 7,743 | 69.4% | 1,312 | $5,102.69 | $14,254.81 |
| Chocolate | Wonka Bar - Triple Dazzle Caramel | Wicked Choccy's | 2,015 | 7,596 | 65.3% | 1,175 | $4,539.07 | $14,071.13 |
| Chocolate | Wonka Bar - Fudge Mallows | Lot's O' Nuts | 1,818 | 6,914 | 66.7% | 1,328 | $4,533.43 | $12,060.17 |
| Chocolate | Wonka Bar - Nutty Crunch Surprise | Lot's O' Nuts | 1,810 | 6,755 | 71.4% | 1,300 | $4,466.01 | $12,353.94 |
| Other | Wonka Gum | Secret Factory | 120 | 478 | 52.0% | 827 | $197.56 | $113.14 |
| Other | Kazookles | The Other Factory | 96 | 371 | **7.7%** | 996 | $184.67 | **−$91.92** |
| Other | Lickable Wallpaper | Secret Factory | 94 | 393 | 50.0% | 924 | $180.91 | $3,749.09 |
| Sugar | Laffy Taffy | Sugar Shack | 10 | 27 | 62.3% | 1,159 | $16.19 | $17.29 |
| Sugar | SweeTARTS | Sugar Shack | 10 | 41 | 46.7% | 1,119 | $19.98 | $8.72 |
| Sugar | Fizzy Lifting Drinks | Sugar Shack | 6 | 21 | 60.0% | 1,058 | $11.02 | $36.23 |
| Sugar | Hair Toffee | The Other Factory | 4 | 17 | 77.8% | 1,101 | $10.60 | $48.90 |
| Sugar | Nerds | Sugar Shack | 4 | 10 | 46.7% | 1,099 | $4.42 | $2.58 |
| Sugar | Everlasting Gobstopper | Secret Factory | 3 | 13 | 80.0% | 893 | $6.03 | $97.97 |
| Sugar | Fun Dip | Sugar Shack | 3 | 8 | 40.0% | 912 | $3.35 | $1.45 |

Two practical insights jump out immediately:
- **Revenue concentration:** The top 5 Chocolate bars generate **92.9%** of sales and **95.1%** of gross profit. Reallocating them is where the real financial impact lives.
- **Hidden tiny-sample SKUs:** Several Sugar products have only **3–10 historical orders** across two years. Moving equipment for 3 orders would waste capital—which is why the Risk Radar automatically flags them.

---

## 4. Methodology: Combining Prediction & Optimization

To stay both accurate and easy to explain to business or government reviewers, the system runs in **four simple stages**:

### Stage 1: Predict Historical Lead Time
We trained and compared three regression models using an **80/20 train/test split** (`8,155` training rows / `2,039` test rows) on `Ship Mode`, `Region`, `Division`, `Product Name`, `Current Factory`, `Units`, `Order Month`, `Order Quarter`, `Order DayOfWeek`, and `Distance Miles`.

| Model | Test MAE (Days) | Test RMSE (Days) | R² Score |
| :--- | ---: | ---: | ---: |
| Ridge Regression | 0.7933 | 0.9836 | 0.6783 |
| **Random Forest (Selected)** | **0.7771** | **0.9577** | **0.6950** |
| HistGradientBoosting | 0.7825 | 0.9588 | 0.6943 |

![Predictive Model Validation and Feature Importance](../../outputs/figures/fig5_model_feature_importance.png)

**What the model taught us:** `Random Forest` achieved the lowest average error (**0.777 days**). Feature importance shows that **`Ship Mode` explains 91.3%** of historical lead-time variation, while `Distance Miles` accounts for **2.5%** (raw correlation `r = 0.0058`). Because historical records never vary which factory makes a given product, simulating a *new* factory requires pairing the ML baseline with a physically grounded transit adjustment:

$$\text{Lead Time}_{\text{new}} = \max\!\left(0,\; \hat{t}_{\text{RF}} + \frac{d_{\text{new}} - d_{\text{current}}}{v_{\text{ship mode}}}\right)$$

where typical road/air speeds are **450 mi/day** (`Standard`), **650 mi/day** (`Second`), **900 mi/day** (`First`), and **1,400 mi/day** (`Same Day`). In plain words: *if a new factory sits 450 miles closer on a Standard Class shipment, delivery takes about 1 day less.*

### Stage 2: Score Every Product–Factory Option
For each product, all five factories are scored from `0` to `1` on **Speed** (60% predicted lead time + 40% distance) and **Net Profit** (`Gross Profit − Estimated Freight`). A user-controlled priority weight $w \in [0, 1]$ blends the two:

$$\text{Composite Score} = w \cdot \text{Speed Score} + (1 - w) \cdot \text{Profit Score}$$

- Setting `w = 0.0` favors **Max Profit**.
- Setting `w = 0.5` balances **Speed & Profit** equally.
- Setting `w = 1.0` favors **Fastest Delivery**.

### Stage 3: Enforce Realistic Factory Capacity Caps
Without a capacity limit, a pure optimizer pushes almost every product to the single most central hub (`Secret Factory`), creating an unrealistic bottleneck. Adding a **Maximum Order Share per Factory** cap (default **45%**) assigns products in order of volume to the best available factory that still has headroom.

### Stage 4: Screen Every Recommendation for Risk
Before showing a plan, the **Risk Radar** automatically flags five real-world hazards:
1. **Profit Erosion (`Critical`):** Any product that stays net-negative even at its best factory.
2. **Factory Overload (`Critical`):** Any factory absorbing **60% or more** of filtered orders.
3. **Equipment Compatibility (`Warning`):** Moving Chocolate bars into factories that currently make only Sugar/Other items (requires line readiness & food-safety checks).
4. **Low Sample Confidence (`Warning`):** Any move backed by fewer than **30 orders**.
5. **Regional Service Trade-off (`Warning`):** Any region whose average lead time gets worse by more than **0.1 days**.

---

## 5. Results & Scenario Comparison

### 5.1 Comparing Four Allocation Strategies
![Speed vs Profit Frontier](../../outputs/figures/fig4_pareto_tradeoff.png)

| Strategy | Avg Distance | Avg Lead Time | Net Profit | Net Margin | Est. CO₂ Saved | Main Takeaway |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Current Static Rules | 1,240 mi | 3.96 days | $69,383 | 48.9% | — | 96.6% stuck in AZ & GA |
| **Phase 1: Balanced (45% Cap, `w=0.5`)** | **976 mi (−21.3%)** | **3.50d (−0.46d)** | **$74,509 (+$5,125)** | **52.6%** | **291 kg (−21.4%)** | Practical, balanced, low overload risk |
| Unconstrained (`w=0.5`, no cap) | 926 mi (−25.4%) | 3.40d (−0.57d) | $75,489 (+$6,106) | 53.2% | 346 kg (−25.5%) | Unfeasible: 98.9% in one plant |
| **Phase 2: Regional Multi-Sourcing** | **515 mi (−58.5%)** | **2.67d (−1.29d)** | **$83,528 (+$14,145)** | **58.9%** | **797 kg (−58.8%)** | Best long-term target; all 5 plants active |

### 5.2 Complete Ranked Reassignment Plan (Phase 1: 45% Cap, `w = 0.50`)
![Profit Impact per Reassignment](../../outputs/figures/fig3_product_reassignment_gains.png)

| Rank | Action | Product Name | Orders | Move | Dist Saved/Order | Lead Saved | Net Profit Change |
| :-: | :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| 1 | Reassign | Wonka Bar -Scrumdiddlyumptious | 2,064 | Lot's O' Nuts → Secret Factory | −376 mi | −0.68d | **+$1,464** |
| 2 | Reassign | Wonka Bar - Fudge Mallows | 1,818 | Lot's O' Nuts → The Other Factory | −366 mi | −0.61d | **+$1,213** |
| 3 | Reassign | Wonka Bar - Milk Chocolate | 2,137 | Wicked Choccy's → Secret Factory | −236 mi | −0.45d | **+$960** |
| 4 | Reassign | Wonka Bar - Triple Dazzle Caramel | 2,015 | Wicked Choccy's → The Other Factory | −205 mi | −0.34d | **+$809** |
| 5 | Reassign | Wonka Bar - Nutty Crunch Surprise | 1,810 | Lot's O' Nuts → Sugar Shack | −178 mi | −0.25d | **+$658** |
| 6 | Reassign | Laffy Taffy | 10 | Sugar Shack → Wicked Choccy's | −360 mi | −1.04d | +$8 |
| 7 | Reassign | SweeTARTS | 10 | Sugar Shack → Secret Factory | −299 mi | −0.78d | +$5 |
| 8 | Reassign | Fizzy Lifting Drinks | 6 | Sugar Shack → Secret Factory | −345 mi | −0.83d | +$4 |
| 9 | Reassign | Hair Toffee | 4 | The Other Factory → Lot's O' Nuts | +21 mi | −0.35d | +$2 |
| 10 | Reassign | Fun Dip | 3 | Sugar Shack → Secret Factory | −458 mi | −0.60d | +$2 |
| 11 | Reassign | Nerds | 4 | Sugar Shack → Wicked Choccy's | −361 mi | −0.33d | +$1 |
| 12 | Reassign | Everlasting Gobstopper | 3 | Secret Factory → The Other Factory | −189 mi | −0.01d | +$1 |
| 13 | Keep | Wonka Gum | 120 | Secret Factory (unchanged) | 0 mi | 0.00d | $0 |
| 14 | Keep | Kazookles | 96 | The Other Factory (unchanged) | 0 mi | 0.00d | $0 |
| 15 | Keep | Lickable Wallpaper | 94 | Secret Factory (unchanged) | 0 mi | 0.00d | $0 |

**Key lesson:** The top **5 Chocolate moves create 99.6% ($5,103 of $5,125)** of all profit gains. The 7 tiny Sugar moves add only **$22 total** and can safely be skipped until demand grows.

### 5.3 Regional Impact & The "Pacific Trade-Off"
![Regional Distance and Lead Time](../../outputs/figures/fig2_regional_distance_lead.png)

| Region | Orders | Current Dist → New Dist | Distance Change | Current Lead → New Lead | Net Profit Change |
| :--- | ---: | :---: | ---: | :---: | ---: |
| Atlantic | 2,986 | 1,458 → 851 mi | **−41.6%** | 3.91 → **2.85d (−1.06d)** | **+$3,446** |
| Interior | 2,335 | 1,021 → 563 mi | **−44.8%** | 4.05 → **3.21d (−0.84d)** | **+$1,989** |
| Gulf | 1,620 | 1,090 → 724 mi | **−33.6%** | 3.96 → **3.32d (−0.64d)** | **+$1,118** |
| Pacific | 3,253 | 1,272 → 1,512 mi | +18.9% | 3.94 → 4.41d (+0.47d) | −$1,428 |

**Why this matters:** Moving Chocolate away from Arizona (`Lot's O' Nuts`) dramatically helps the East Coast, Gulf, and Midwest—but pushes **Pacific** customers farther away by **240 miles (+0.47 days)**. This directly proves why **Phase 2 dual-sourcing** (keeping `Lot's O' Nuts` open to serve Pacific customers while Midwest hubs serve the rest of North America) is the strongest strategic endgame.

Under Phase 2 dual-sourcing, order shares balance naturally across **every single plant**: `Wicked Choccy's` (34.0%), `Lot's O' Nuts` (31.3%), `Secret Factory` (16.2%), `The Other Factory` (15.6%), and `Sugar Shack` (2.9%).

---

## 6. Risk Radar Summary

Under the **Phase 1 balanced plan (45% cap)**, the system flags **14 alerts** (1 Critical, 13 Warning), eliminating the **Factory Overload** critical alert seen in the unconstrained plan (where `Secret Factory` absorbed **98.9%** of volume):

- **Critical — Profit Erosion (`Kazookles`):** Projected net profit is **−$91.92** (**−7.6%** aggregate net margin; −8.2% mean order-level margin) even at the best factory. Reallocation cannot fix a pricing problem—this SKU needs a price review, pack-size bundle, or minimum order quantity.
- **Warning — Equipment Compatibility (5 Chocolate SKUs):** `Secret Factory`, `The Other Factory`, and `Sugar Shack` do not currently produce Chocolate. Verify tempering lines, cooling capacity, and allergen controls before moving SKUs.
- **Warning — Low Sample Confidence (7 SKUs):** Only 3–10 historical orders exist for these Sugar items; pause relocation until demand justifies switching costs.
- **Warning — Regional Service Trade-off (`Pacific`):** +0.47 days average lead time under single-factory allocation.

---

## 7. Actionable Phased Roadmap

1. **Immediate (0–3 Months) — Protect Margins & Validate Readiness:**
   - Reprice or bundle `Kazookles` to remove negative net margins.
   - Audit Chocolate line readiness and throughput at `Secret Factory` and `The Other Factory`.
   - Adopt the live **`Nassau Candy Logistics Command`** dashboard before every planning review so teams can simulate `Balanced`, `Max Profit`, `Fastest`, and `No Cap` modes on demand.
2. **Phase 1 (3–12 Months) — Pilot High-Impact Chocolate Moves:**
   - Start by piloting `Wonka Bar -Scrumdiddlyumptious` and `Wonka Bar - Milk Chocolate` at `Secret Factory` and `Wonka Bar - Fudge Mallows` at `The Other Factory`.
   - Keep the 7 low-volume Sugar SKUs unchanged to avoid wasted switching costs.
3. **Phase 2 (12–24 Months) — Launch Regional Dual-Sourcing:**
   - Duplicate top Chocolate SKUs across regional hubs so West Coast demand stays anchored at `Lot's O' Nuts`, Southeast/Atlantic at `Wicked Choccy's`, and Interior/Gulf at `Secret Factory` and `The Other Factory`.
   - Target up to **58.5% distance reduction** and **+$14,145 net profit gain** without abandoning any plant.

---

## 8. Limitations & Next Steps

- **Real freight tariffs & road distances:** Replace Haversine miles and flat multipliers with actual carrier zone rates and road-network routing.
- **True capacity & retooling costs:** Feed exact machine capacities, labor shifts, and one-time switching costs into a mixed-integer linear program (MILP).
- **Seasonal spikes:** Test holiday demand peaks separately rather than relying purely on full-year averages.
- **Verified carbon accounting:** Replace parcel weight proxies with audited SKU weights and carrier fuel records.

---

## 9. Conclusion

This project elevates Nassau Candy Distributor from descriptive analytics to intelligent decision-making. By combining predictive modeling with optimization logic, it provides actionable factory reallocation recommendations that improve shipping efficiency without sacrificing profitability, making it fundamentally different in purpose, methodology, and business value.

---

## Appendix: 2-Minute Explanation Guide

If you are presenting this project in class, a review, or to stakeholders, use this quick flow:
1. **The Problem:** *"Right now, 96.6% of orders ship from two corner factories in Arizona and Georgia—so East Coast customers wait longer and freight eats into margins."*
2. **The Smart Catch:** *"Before modeling, we audited the data and caught a +2,000-day shift in the raw ship dates, recovering clean delivery times matching every ship mode."*
3. **How It Works:** *"We trained a Random Forest model (MAE = 0.78 days) and paired it with a distance-based transit adjustment, a Speed-vs-Profit optimizer, capacity caps, and an automated Risk Radar—all live inside our Streamlit app."*
4. **The Payoff:** *"Moving just 5 Chocolate bars under a balanced 45% plant cap cuts 2.69 million shipping miles (−21.3%), speeds delivery by 0.46 days, adds +$5,125 net profit, and lowers estimated CO₂ by 21.4%—while Phase 2 dual-sourcing unlocks −58.5% distance without hurting the Pacific region."*
5. **The Safety Net:** *"Our Risk Radar warns against moving tiny 3-order Sugar items, flags Kazookles for losing money even after optimization, and blocks overloading one plant."*
