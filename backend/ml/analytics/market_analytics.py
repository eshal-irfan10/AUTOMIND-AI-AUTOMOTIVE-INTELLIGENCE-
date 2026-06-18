from __future__ import annotations

from collections import defaultdict

import pandas as pd

from ml.data.listings_scraper import load_listings_csv
from ml.recommendation.vehicle_profiles import VEHICLE_PROFILES


def _load_dataframe() -> pd.DataFrame:
    df = pd.DataFrame(load_listings_csv())
    df["year"] = df["year"].astype(int)
    df["price_pkr"] = df["price_pkr"].astype(int)
    df["mileage_km"] = df["mileage_km"].astype(int)
    return df


def get_market_analytics() -> dict:
    df = _load_dataframe()
    total = len(df)

    brand_group = (
        df.groupby("brand")
        .agg(listings=("brand", "count"), avg_price_pkr=("price_pkr", "mean"))
        .reset_index()
        .sort_values("listings", ascending=False)
    )

    brand_popularity = []
    for _, row in brand_group.iterrows():
        brand_popularity.append(
            {
                "brand": row["brand"],
                "listings": int(row["listings"]),
                "avg_price_pkr": int(round(row["avg_price_pkr"])),
                "market_share_pct": round((row["listings"] / total) * 100, 1),
            }
        )

    fuel_group = df.groupby("fuel_type").size().reset_index(name="count")
    fuel_trends = []
    for _, row in fuel_group.iterrows():
        fuel_trends.append(
            {
                "fuel_type": row["fuel_type"],
                "count": int(row["count"]),
                "percentage": round((row["count"] / total) * 100, 1),
            }
        )

    year_group = (
        df.groupby("year")
        .agg(
            listings=("year", "count"),
            avg_price_pkr=("price_pkr", "mean"),
            ev_hybrid_count=("fuel_type", lambda s: ((s == "Electric") | (s == "Hybrid")).sum()),
        )
        .reset_index()
        .sort_values("year")
    )

    price_trends = []
    ev_adoption_trend = []
    for _, row in year_group.iterrows():
        ev_pct = round((row["ev_hybrid_count"] / row["listings"]) * 100, 1) if row["listings"] else 0
        price_trends.append(
            {
                "year": int(row["year"]),
                "avg_price_pkr": int(round(row["avg_price_pkr"])),
                "listings": int(row["listings"]),
            }
        )
        ev_adoption_trend.append(
            {
                "year": int(row["year"]),
                "ev_hybrid_pct": ev_pct,
                "electric_pct": round(
                    (df[(df["year"] == row["year"]) & (df["fuel_type"] == "Electric")].shape[0] / row["listings"]) * 100,
                    1,
                )
                if row["listings"]
                else 0,
            }
        )

    city_group = (
        df.groupby("city")
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(8)
    )
    city_distribution = [
        {"city": row["city"], "listings": int(row["count"])} for _, row in city_group.iterrows()
    ]

    body_counts: dict[str, int] = defaultdict(int)
    for vehicle in VEHICLE_PROFILES:
        body_counts[vehicle["body_type"]] += 1
    body_type_mix = [
        {"body_type": body, "count": count} for body, count in sorted(body_counts.items(), key=lambda x: -x[1])
    ]

    electric_count = int((df["fuel_type"] == "Electric").sum())
    hybrid_count = int((df["fuel_type"] == "Hybrid").sum())

    return {
        "total_listings": total,
        "total_brands": int(df["brand"].nunique()),
        "avg_market_price_pkr": int(round(df["price_pkr"].mean())),
        "median_price_pkr": int(round(df["price_pkr"].median())),
        "ev_adoption_pct": round((electric_count / total) * 100, 1),
        "hybrid_adoption_pct": round((hybrid_count / total) * 100, 1),
        "green_adoption_pct": round(((electric_count + hybrid_count) / total) * 100, 1),
        "top_brand": brand_popularity[0]["brand"] if brand_popularity else "N/A",
        "brand_popularity": brand_popularity,
        "fuel_trends": fuel_trends,
        "price_trends": price_trends,
        "ev_adoption_trend": ev_adoption_trend,
        "city_distribution": city_distribution,
        "body_type_mix": body_type_mix,
    }
