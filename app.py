"""Streamlit app: predict a customer's segment from seven inputs.

Run from the project root:  uv run streamlit run app.py
(Train the model first with:  uv run python train.py)
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from segments import FEATURES

MODELS = Path(__file__).parent / "models"

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️")


@st.cache_resource
def load_artifacts():
    kmeans = joblib.load(MODELS / "kmeans_model.pkl")
    scaler = joblib.load(MODELS / "scaler.pkl")
    info = json.loads((MODELS / "segment_info.json").read_text(encoding="utf-8"))
    return kmeans, scaler, info


try:
    kmeans, scaler, info = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run `uv run python train.py` first.")
    st.stop()

st.title("Customer Segmentation App")
st.write("Enter customer details to find out which segment they belong to.")

age = st.number_input("Age", min_value=18, max_value=100, value=35)
income = st.number_input("Annual income", min_value=0, max_value=200_000, value=50_000)
total_spending = st.number_input(
    "Total spending (sum of purchases in the last 2 years)", min_value=0, max_value=5_000, value=1_000
)
num_web_purchases = st.number_input("Number of web purchases", min_value=0, max_value=100, value=10)
num_store_purchases = st.number_input("Number of store purchases", min_value=0, max_value=100, value=10)
num_web_visits = st.number_input("Web visits per month", min_value=0, max_value=50, value=3)
recency = st.number_input("Recency (days since last purchase)", min_value=0, max_value=365, value=30)

if st.button("Predict segment"):
    # Column order must match the order used when the scaler was fitted.
    customer = pd.DataFrame(
        [[age, income, total_spending, num_web_purchases, num_store_purchases, num_web_visits, recency]],
        columns=FEATURES,
    )
    cluster = int(kmeans.predict(scaler.transform(customer))[0])
    segment = info["clusters"][str(cluster)]

    st.success(f"Segment: {segment['name']}")
    st.write(segment["description"])
    st.subheader("Recommended marketing action")
    st.write(segment["action"])

    st.subheader("How this segment looks on average")
    st.caption(
        f"{segment['customers']} customers ({segment['customer_share_pct']}% of the base) "
        f"generating {segment['spend_share_pct']}% of total spending."
    )
    average = pd.DataFrame({"Segment average": segment["profile"], "This customer": customer.iloc[0]})
    st.dataframe(average.round(1))
