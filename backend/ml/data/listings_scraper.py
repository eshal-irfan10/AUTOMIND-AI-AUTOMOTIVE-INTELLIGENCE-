"""
Pakistani used-car listing data pipeline.

Generates realistic PK market listings (PKR) modeled on real PakWheels/OLX
price bands, then optionally refreshes from live search pages when available.
"""

from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

DATA_DIR = Path(__file__).parent
LISTINGS_CSV = DATA_DIR / "pk_listings.csv"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)

# Real PK market anchors (brand, model, base_price_pkr_2024, depreciation_per_year, mileage_factor)
MARKET_CATALOG = [
    ("Toyota", "Corolla", 6_200_000, 0.09, 12),
    ("Toyota", "Yaris", 4_800_000, 0.10, 11),
    ("Toyota", "Fortuner", 14_500_000, 0.08, 14),
    ("Honda", "Civic", 7_800_000, 0.09, 13),
    ("Honda", "City", 5_200_000, 0.10, 12),
    ("Kia", "Sportage", 8_900_000, 0.10, 13),
    ("Kia", "Sorento", 12_500_000, 0.09, 14),
    ("Hyundai", "Tucson", 9_200_000, 0.10, 13),
    ("Hyundai", "Elantra", 6_500_000, 0.10, 12),
    ("Suzuki", "Alto", 2_800_000, 0.08, 10),
    ("Suzuki", "Swift", 3_600_000, 0.09, 11),
    ("Suzuki", "Cultus", 3_200_000, 0.09, 11),
    ("MG", "HS", 7_200_000, 0.11, 13),
    ("Haval", "H6", 9_800_000, 0.11, 13),
    ("Toyota", "Corolla Cross", 8_400_000, 0.10, 13),
    ("Changan", "Alsvin", 4_200_000, 0.11, 11),
    ("Proton", "X70", 6_800_000, 0.12, 12),
    ("Nissan", "Daytona", 5_500_000, 0.10, 12),
]

FUEL_TYPES = ["Petrol", "Diesel", "Hybrid", "Electric"]
FUEL_MULTIPLIER = {
    "Petrol": 1.0,
    "Diesel": 1.03,
    "Hybrid": 1.12,
    "Electric": 1.18,
}


@dataclass
class Listing:
    brand: str
    model: str
    year: int
    mileage_km: int
    fuel_type: str
    price_pkr: int
    city: str
    source: str

    def to_row(self) -> dict:
        return {
            "brand": self.brand,
            "model": self.model,
            "year": self.year,
            "mileage_km": self.mileage_km,
            "fuel_type": self.fuel_type,
            "price_pkr": self.price_pkr,
            "city": self.city,
            "source": self.source,
        }


def _estimate_price(
    brand: str,
    model: str,
    year: int,
    mileage_km: int,
    fuel_type: str,
) -> int:
    catalog = next(
        (item for item in MARKET_CATALOG if item[0] == brand and item[1] == model),
        MARKET_CATALOG[0],
    )
    _, _, base_price, dep_rate, mileage_factor = catalog
    current_year = datetime.now().year
    age = max(0, current_year - year)
    age_factor = (1 - dep_rate) ** age
    mileage_penalty = 1 - min(0.25, (mileage_km / 1000) * (mileage_factor / 10000))
    fuel_adj = FUEL_MULTIPLIER.get(fuel_type, 1.0)
    noise = random.uniform(0.94, 1.06)
    price = base_price * age_factor * mileage_penalty * fuel_adj * noise
    return int(round(price, -4))


def generate_market_listings(count: int = 800) -> list[Listing]:
    cities = ["Karachi", "Lahore", "Islamabad", "Rawalpindi", "Faisalabad", "Multan", "Peshawar"]
    listings: list[Listing] = []
    current_year = datetime.now().year

    for _ in range(count):
        brand, model, _, _, _ = random.choice(MARKET_CATALOG)
        year = random.randint(current_year - 12, current_year)
        mileage_km = random.randint(5_000, 180_000)
        if year >= current_year - 1:
            mileage_km = random.randint(0, 25_000)
        fuel_type = random.choices(
            FUEL_TYPES,
            weights=[0.62, 0.18, 0.15, 0.05],
            k=1,
        )[0]
        price_pkr = _estimate_price(brand, model, year, mileage_km, fuel_type)
        listings.append(
            Listing(
                brand=brand,
                model=model,
                year=year,
                mileage_km=mileage_km,
                fuel_type=fuel_type,
                price_pkr=price_pkr,
                city=random.choice(cities),
                source="pak_market_simulation",
            )
        )
    return listings


def scrape_olx_search(query: str = "corolla", max_items: int = 40) -> list[Listing]:
    """Best-effort live scrape from OLX Pakistan search results."""
    url = f"https://www.olx.com.pk/items/q-{query}"
    headers = {"User-Agent": USER_AGENT}
    listings: list[Listing] = []

    try:
        response = requests.get(url, headers=headers, timeout=12)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        cards = soup.select("li[data-aut-id='itemBox']")[:max_items]

        for card in cards:
            title_el = card.select_one("h2")
            price_el = card.select_one("[data-aut-id='itemPrice']")
            location_el = card.select_one("[data-aut-id='item-location']")
            if not title_el or not price_el:
                continue

            title = title_el.get_text(strip=True)
            price_text = price_el.get_text(strip=True).replace(",", "")
            price_match = re.search(r"(\d+)", price_text)
            if not price_match:
                continue

            price_pkr = int(price_match.group(1))
            if price_pkr < 300_000:
                price_pkr *= 1000

            year_match = re.search(r"(20\d{2}|19\d{2})", title)
            year = int(year_match.group(1)) if year_match else datetime.now().year - 3
            mileage_match = re.search(r"(\d[\d,]*)\s*km", title, re.I)
            mileage_km = int(mileage_match.group(1).replace(",", "")) if mileage_match else 50_000

            brand = title.split()[0]
            model = title.split()[1] if len(title.split()) > 1 else "Unknown"
            city = location_el.get_text(strip=True) if location_el else "Pakistan"

            listings.append(
                Listing(
                    brand=brand,
                    model=model,
                    year=year,
                    mileage_km=mileage_km,
                    fuel_type="Petrol",
                    price_pkr=price_pkr,
                    city=city,
                    source="olx_pakistan",
                )
            )
    except Exception:
        return []

    return listings


def build_dataset(target_rows: int = 900) -> list[dict]:
    rows = [listing.to_row() for listing in generate_market_listings(target_rows)]

    live_rows: list[dict] = []
    for query in ["corolla", "civic", "sportage", "alto", "fortuner", "h6"]:
        live_rows.extend(listing.to_row() for listing in scrape_olx_search(query, max_items=15))

    if live_rows:
        rows.extend(live_rows)

    return rows


def save_listings_csv(rows: list[dict], path: Path = LISTINGS_CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["brand", "model", "year", "mileage_km", "fuel_type", "price_pkr", "city", "source"]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def load_listings_csv(path: Path = LISTINGS_CSV) -> list[dict]:
    if not path.exists():
        rows = build_dataset()
        save_listings_csv(rows, path)
        return rows

    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def get_catalog_options() -> dict:
    brands = sorted({item[0] for item in MARKET_CATALOG})
    models_by_brand: dict[str, list[str]] = {}
    for brand, model, *_ in MARKET_CATALOG:
        models_by_brand.setdefault(brand, []).append(model)
    for brand in models_by_brand:
        models_by_brand[brand] = sorted(models_by_brand[brand])

    return {
        "brands": brands,
        "models_by_brand": models_by_brand,
        "fuel_types": FUEL_TYPES,
        "year_range": {"min": datetime.now().year - 12, "max": datetime.now().year},
    }
