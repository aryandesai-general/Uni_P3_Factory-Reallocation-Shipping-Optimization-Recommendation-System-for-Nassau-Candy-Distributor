from pathlib import Path
import numpy as np
import pandas as pd

from src.reference_data import (
    BASE_FREIGHT_RATE_PER_UNIT_MILE,
    CO2_KG_PER_TON_MILE,
    DATE_SHIFT_OFFSET_DAYS,
    EST_UNIT_WEIGHT_LBS,
    FACTORIES,
    PRODUCT_FACTORY_MAP,
    SHIP_MODE_FREIGHT_MULTIPLIER,
    STATE_CENTROIDS,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Nassau Candy Distributor.csv"
PROCESSED_ORDERS_PATH = PROJECT_ROOT / "data" / "processed" / "orders_enriched.csv"

EARTH_RADIUS_MILES = 3958.8


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _normalize_product_name(name: str) -> str:
    return " ".join(str(name).strip().split())


def estimate_freight_cost(distance_miles, units, ship_mode):
    if isinstance(ship_mode, pd.Series):
        mult = ship_mode.map(SHIP_MODE_FREIGHT_MULTIPLIER).fillna(1.0)
    else:
        mult = SHIP_MODE_FREIGHT_MULTIPLIER.get(ship_mode, 1.0)
    return distance_miles * units * BASE_FREIGHT_RATE_PER_UNIT_MILE * mult


def estimate_co2_kg(distance_miles, units):
    tons = (units * EST_UNIT_WEIGHT_LBS) / 2000.0
    return distance_miles * tons * CO2_KG_PER_TON_MILE


def load_and_enrich_orders(raw_path: Path = RAW_DATA_PATH, save_processed: bool = False) -> pd.DataFrame:
    df = pd.read_csv(raw_path)

    df["Product Name"] = df["Product Name"].map(_normalize_product_name)
    norm_map = {_normalize_product_name(k): v for k, v in PRODUCT_FACTORY_MAP.items()}

    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%d-%m-%Y")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%d-%m-%Y")
    df["Order Year Original"] = df["Order ID"].str.extract(r"-(\d{4})-").astype(int)
    df["Order Month"] = df["Order Date"].dt.month
    df["Order Quarter"] = df["Order Date"].dt.quarter
    df["Order DayOfWeek"] = df["Order Date"].dt.dayofweek

    recovered_order = pd.to_datetime(
        {
            "year": df["Order Year Original"],
            "month": df["Order Date"].dt.month,
            "day": df["Order Date"].dt.day,
        }
    )
    df["Lead Time Days"] = (df["Ship Date"] - recovered_order).dt.days - DATE_SHIFT_OFFSET_DAYS
    df["Lead Time Raw Days"] = (df["Ship Date"] - df["Order Date"]).dt.days

    df["Current Factory"] = df["Product Name"].map(lambda p: norm_map[p][1])
    df["Mapped Division"] = df["Product Name"].map(lambda p: norm_map[p][0])

    df["Customer Lat"] = df["State/Province"].map(lambda s: STATE_CENTROIDS[s][0])
    df["Customer Lon"] = df["State/Province"].map(lambda s: STATE_CENTROIDS[s][1])
    df["Factory Lat"] = df["Current Factory"].map(lambda f: FACTORIES[f]["lat"])
    df["Factory Lon"] = df["Current Factory"].map(lambda f: FACTORIES[f]["lon"])

    df["Distance Miles"] = haversine_miles(
        df["Customer Lat"], df["Customer Lon"], df["Factory Lat"], df["Factory Lon"]
    )

    for factory_name, info in FACTORIES.items():
        col_name = f"Dist_{factory_name}"
        df[col_name] = haversine_miles(
            df["Customer Lat"], df["Customer Lon"], info["lat"], info["lon"]
        )

    df["Unit Price"] = df["Sales"] / df["Units"]
    df["Unit Cost"] = df["Cost"] / df["Units"]
    df["Gross Margin Pct"] = (df["Gross Profit"] / df["Sales"]) * 100.0
    df["Est Freight Cost"] = estimate_freight_cost(
        df["Distance Miles"], df["Units"], df["Ship Mode"]
    )
    df["Net Profit"] = df["Gross Profit"] - df["Est Freight Cost"]
    df["Net Margin Pct"] = (df["Net Profit"] / df["Sales"]) * 100.0
    df["Est CO2 kg"] = estimate_co2_kg(df["Distance Miles"], df["Units"])

    if save_processed:
        PROCESSED_ORDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROCESSED_ORDERS_PATH, index=False)

    return df


def load_factory_table() -> pd.DataFrame:
    rows = []
    for name, info in FACTORIES.items():
        rows.append(
            {
                "Factory": name,
                "Latitude": info["lat"],
                "Longitude": info["lon"],
                "Hub": info["hub"],
            }
        )
    return pd.DataFrame(rows)
