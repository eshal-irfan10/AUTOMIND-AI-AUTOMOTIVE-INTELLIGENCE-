"""Monthly Pakistani auto market demand time series."""

from __future__ import annotations

import csv
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent
MONTHLY_CSV = DATA_DIR / "monthly_demand.csv"

# Seasonality: higher sales Oct-Dec (wedding season), lower Jun-Aug
MONTHLY_SEASONALITY = {
    1: 0.92,
    2: 0.95,
    3: 1.02,
    4: 1.05,
    5: 1.08,
    6: 0.88,
    7: 0.85,
    8: 0.90,
    9: 1.00,
    10: 1.12,
    11: 1.18,
    12: 1.15,
}


def generate_monthly_demand(months: int = 48) -> pd.DataFrame:
    random.seed(42)
    np.random.seed(42)

    end = datetime.now().replace(day=1)
    dates = pd.date_range(end=end, periods=months, freq="MS")[::-1]
    dates = sorted(dates)

    rows = []
    base_demand = 620
    for i, date in enumerate(dates):
        trend = 1 + (i * 0.012)
        seasonal = MONTHLY_SEASONALITY[date.month]
        noise = random.uniform(0.94, 1.06)
        ev_boost = 1 + (i * 0.003) if date.year >= 2023 else 1.0
        sales = int(round(base_demand * trend * seasonal * noise * ev_boost))
        avg_price = int(4_800_000 + (i * 45_000) + random.randint(-120_000, 120_000))

        rows.append(
            {
                "month": date.strftime("%Y-%m"),
                "sales_count": sales,
                "avg_price_pkr": avg_price,
            }
        )

    return pd.DataFrame(rows)


def load_monthly_demand() -> pd.DataFrame:
    if not MONTHLY_CSV.exists():
        df = generate_monthly_demand()
        save_monthly_demand(df)
        return df

    df = pd.read_csv(MONTHLY_CSV)
    df["month"] = df["month"].astype(str)
    return df


def save_monthly_demand(df: pd.DataFrame, path: Path = MONTHLY_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
