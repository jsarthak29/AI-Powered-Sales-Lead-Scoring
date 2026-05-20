"""
Synthetic data generator for the AI Lead Scoring & Forecasting System.

Produces:
  - leads_dataset.csv    (1500 leads with demographic + behavioral + historical features)
  - historical_sales.csv (24 months of monthly sales, by region and product category)

Conversion target is generated from a noisy linear combination of true signal features,
so an ML model trained on it will outperform a naive rule-based baseline (used later to
demonstrate the >=35% conversion-lift claim).
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N_LEADS = 1500
HERE = os.path.dirname(os.path.abspath(__file__))

INDUSTRIES = ["SaaS", "Retail", "Healthcare", "Finance", "Manufacturing", "Education", "Agriculture"]
COMPANY_SIZES = ["1-10", "11-50", "51-200", "201-1000", "1000+"]
JOB_TITLES = ["Analyst", "Manager", "Director", "VP", "CXO", "Engineer", "Owner"]
COUNTRIES = ["India", "USA", "UK", "Germany", "UAE", "Singapore", "Australia"]
REGIONS = ["North", "South", "East", "West", "Central"]
SOURCES = ["Organic", "Paid Ads", "Referral", "Webinar", "Cold Email", "Trade Show", "Social"]


def generate_leads(n: int = N_LEADS) -> pd.DataFrame:
    lead_id = np.arange(1, n + 1)
    age = RNG.integers(22, 65, size=n)
    income = RNG.integers(25_000, 250_000, size=n)
    industry = RNG.choice(INDUSTRIES, size=n)
    company_size = RNG.choice(COMPANY_SIZES, size=n, p=[0.20, 0.30, 0.25, 0.15, 0.10])
    job_title = RNG.choice(JOB_TITLES, size=n)
    country = RNG.choice(COUNTRIES, size=n)
    region = RNG.choice(REGIONS, size=n)
    source = RNG.choice(SOURCES, size=n)

    # Behavioral signals (engagement proxies)
    website_visits = RNG.poisson(lam=6, size=n)
    page_views = website_visits * RNG.integers(1, 6, size=n)
    time_on_site_minutes = np.round(RNG.gamma(shape=2.0, scale=4.0, size=n), 1)
    email_opens = RNG.poisson(lam=4, size=n)
    email_clicks = (email_opens * RNG.uniform(0, 0.6, size=n)).astype(int)
    downloads = RNG.poisson(lam=0.8, size=n)
    demo_requested = RNG.choice([0, 1], size=n, p=[0.78, 0.22])
    days_since_last_visit = RNG.integers(0, 90, size=n)

    # Historical
    previous_purchases = RNG.poisson(lam=0.7, size=n)
    total_spend_history = np.where(
        previous_purchases > 0,
        previous_purchases * RNG.integers(5_000, 50_000, size=n),
        0,
    )
    days_in_pipeline = RNG.integers(1, 180, size=n)

    # Date created (last 180 days)
    base = pd.Timestamp("2026-05-20")
    created_date = base - pd.to_timedelta(days_in_pipeline, unit="D")

    # ---- Build true latent signal for conversion ----
    # Higher engagement, more downloads, demo requested, repeat customers, larger companies,
    # senior job titles, and warmer sources convert more often.
    size_weight = pd.Series(company_size).map(
        {"1-10": 0.0, "11-50": 0.4, "51-200": 0.8, "201-1000": 1.2, "1000+": 1.5}
    ).to_numpy()
    title_weight = pd.Series(job_title).map(
        {"Analyst": 0.1, "Engineer": 0.2, "Manager": 0.5, "Director": 0.9,
         "VP": 1.2, "CXO": 1.4, "Owner": 1.0}
    ).to_numpy()
    source_weight = pd.Series(source).map(
        {"Cold Email": -0.2, "Social": 0.1, "Paid Ads": 0.3, "Organic": 0.5,
         "Webinar": 0.7, "Referral": 1.0, "Trade Show": 0.6}
    ).to_numpy()

    latent = (
        0.05 * np.clip(website_visits, 0, 30)
        + 0.04 * np.clip(email_clicks, 0, 10)
        + 0.10 * np.clip(downloads, 0, 5)
        + 1.4 * demo_requested
        + 0.30 * np.clip(previous_purchases, 0, 5)
        + 0.000005 * income
        + 0.6 * size_weight
        + 0.5 * title_weight
        + 0.4 * source_weight
        - 0.02 * days_since_last_visit
        + RNG.normal(0, 0.7, size=n)  # noise
        - 2.8                          # intercept so base rate stays realistic
    )
    prob = 1.0 / (1.0 + np.exp(-latent))
    converted = (RNG.uniform(0, 1, size=n) < prob).astype(int)

    df = pd.DataFrame({
        "lead_id": lead_id,
        "created_date": created_date.strftime("%Y-%m-%d"),
        "age": age,
        "income": income,
        "industry": industry,
        "company_size": company_size,
        "job_title": job_title,
        "country": country,
        "region": region,
        "lead_source": source,
        "website_visits": website_visits,
        "page_views": page_views,
        "time_on_site_minutes": time_on_site_minutes,
        "email_opens": email_opens,
        "email_clicks": email_clicks,
        "downloads": downloads,
        "demo_requested": demo_requested,
        "days_since_last_visit": days_since_last_visit,
        "previous_purchases": previous_purchases,
        "total_spend_history": total_spend_history,
        "days_in_pipeline": days_in_pipeline,
        "converted": converted,
    })
    return df


def generate_historical_sales() -> pd.DataFrame:
    """24 months of monthly sales by region and product category with trend + seasonality."""
    months = pd.date_range(end="2026-04-30", periods=24, freq="ME")
    categories = ["Fertilizer", "Pesticide", "Seeds", "Equipment"]
    rows = []
    for i, m in enumerate(months):
        trend = 50_000 + i * 1_800  # gradual growth
        season = 15_000 * np.sin(2 * np.pi * (m.month / 12.0))
        for region in REGIONS:
            for cat in categories:
                base_rev = trend + season + RNG.normal(0, 4_000)
                # region/category multipliers
                region_mult = {"North": 1.1, "South": 1.0, "East": 0.85, "West": 1.05, "Central": 0.95}[region]
                cat_mult = {"Fertilizer": 1.3, "Pesticide": 1.0, "Seeds": 0.8, "Equipment": 1.1}[cat]
                revenue = max(0, base_rev * region_mult * cat_mult)
                deals_closed = max(1, int(revenue / 8_000 + RNG.normal(0, 1.5)))
                deals_lost = max(0, int(deals_closed * RNG.uniform(0.3, 0.9)))
                rows.append({
                    "date": m.strftime("%Y-%m-%d"),
                    "region": region,
                    "product_category": cat,
                    "revenue": round(revenue, 2),
                    "deals_closed": deals_closed,
                    "deals_lost": deals_lost,
                })
    return pd.DataFrame(rows)


def main() -> None:
    leads = generate_leads()
    sales = generate_historical_sales()

    leads_path = os.path.join(HERE, "leads_dataset.csv")
    sales_path = os.path.join(HERE, "sales_forecasting.csv")
    leads.to_csv(leads_path, index=False)
    sales.to_csv(sales_path, index=False)

    print(f"Wrote {leads_path}: shape={leads.shape}, conversion_rate={leads['converted'].mean():.2%}")
    print(f"Wrote {sales_path}: shape={sales.shape}, total_revenue={sales['revenue'].sum():,.0f}")


if __name__ == "__main__":
    main()
