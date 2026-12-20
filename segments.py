"""Shared logic for the customer segmentation project.

Used by train.py (model training), app.py (Streamlit app) and the notebook.
"""

import pandas as pd

FEATURES = [
    "Age",
    "Income",
    "Total_Spending",
    "NumWebPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "Recency",
]

SPEND_COLUMNS = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
]

REFERENCE_YEAR = 2025  # Age = REFERENCE_YEAR - Year_Birth
N_CLUSTERS = 6
RANDOM_STATE = 42

# Descriptions and marketing actions are tied to the segment *names*, so they
# stay correct even if K-Means numbers the clusters differently on a re-run.
SEGMENT_INFO = {
    "Premium Spenders": {
        "description": "High income, highest spending, buy mostly in store, rarely browse the website.",
        "action": "Run a VIP loyalty programme with early access to premium wine and gold products. These customers are the revenue core, so retention matters more than discounts.",
    },
    "Affluent Seniors": {
        "description": "Older, high income and high spending, store-focused with few web visits.",
        "action": "Reach them through in-store service, catalogues and direct mail. Offer wine and meat bundles rather than online promotions.",
    },
    "Active Online Shoppers": {
        "description": "Mid-to-high income, high spending, the most web purchases and many web visits.",
        "action": "Use web-first marketing: personalised emails, free-shipping thresholds, online-only bundles and retargeting of abandoned visits.",
    },
    "Older Budget Shoppers": {
        "description": "Older, moderate income, low spending, many web visits but few purchases.",
        "action": "Offer value bundles and seasonal discounts through low-cost channels such as email. They browse a lot, so a clear price incentive may convert them.",
    },
    "Recent Budget Customers": {
        "description": "Low income and low spending, but they purchased very recently.",
        "action": "Send onboarding and second-purchase nudges with entry-level offers, while they are still engaged.",
    },
    "Lapsing Budget Customers": {
        "description": "Low income, low spending, and have not bought for a long time.",
        "action": "Run a low-cost win-back email with a time-limited offer. If they do not respond, stop spending marketing budget on them.",
    },
}


def load_and_clean(path):
    """Load the CSV, remove bad records and add the engineered features."""
    df = pd.read_csv(path).dropna()
    # Remove impossible birth years (1893, 1899, 1900) and the single
    # 666,666 income record, which would otherwise distort the scaling.
    df = df[(df["Year_Birth"] >= 1920) & (df["Income"] < 600_000)].copy()
    df["Age"] = REFERENCE_YEAR - df["Year_Birth"]
    df["Total_Spending"] = df[SPEND_COLUMNS].sum(axis=1)
    return df


def name_segments(profile):
    """Map cluster ids to segment names from the cluster-mean profile.

    `profile` is df.groupby("Cluster")[FEATURES].mean(). Names are assigned
    with rules (spending rank, age, recency), so they do not depend on the
    arbitrary cluster numbers. The rules assume six clusters on this dataset.
    """
    if len(profile) != 6:
        raise ValueError("name_segments expects exactly 6 clusters.")

    by_spend = profile["Total_Spending"].sort_values(ascending=False).index.tolist()
    top_two, mid, low_three = by_spend[:2], by_spend[2], by_spend[3:]

    names = {}
    younger, older = sorted(top_two, key=lambda c: profile.loc[c, "Age"])
    names[younger] = "Premium Spenders"
    names[older] = "Affluent Seniors"
    names[mid] = "Active Online Shoppers"

    oldest = profile.loc[low_three, "Age"].idxmax()
    names[oldest] = "Older Budget Shoppers"
    recent, lapsing = sorted(
        [c for c in low_three if c != oldest], key=lambda c: profile.loc[c, "Recency"]
    )
    names[recent] = "Recent Budget Customers"
    names[lapsing] = "Lapsing Budget Customers"
    return {int(k): v for k, v in names.items()}
