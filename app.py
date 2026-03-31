import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Load saved model
model = joblib.load("final_product_model.pkl") if os.path.exists("final_product_model.pkl") else None

# Sample list of categories for dropdown
available_categories = ["Electronics", "Clothing", "Books", "Home & Kitchen", "Toys", "Beauty", "Sports", "Stationery"]

# Streamlit UI
st.set_page_config(page_title="SmartSale Forecast System")
st.title("📊 SmartSale Forecast System")

st.markdown("""
Welcome to the **SmartSale Forecast System** — predict whether a product will be **Fast-Moving** or **Slow-Moving** based on its price, discount, rating, and category.
""")

# Input fields
cat = st.selectbox("Product Category", options=available_categories)
price = st.number_input("Product Price (₹)", min_value=0.0, value=500.0, step=10.0)
discount = st.slider("Discount (%)", min_value=0, max_value=100, value=20)
rating = st.slider("Product Rating", min_value=1.0, max_value=5.0, value=4.0, step=0.1)

# Predict button
if st.button("🔍 Predict Product Movement"):
    if model is None:
        st.error("Model not found. Please make sure 'final_product_model.pkl' exists.")
    else:
        # Create input DataFrame
        row = pd.DataFrame([{
            "Category": cat,
            "Price": int(round(price)),
            "Discount": float(discount),
            "Rating": float(rating)
        }])

        # Feature Engineering (same as training)
        row["EffectivePrice"] = (row["Price"] * (1 - row["Discount"] / 100.0)).round(0).astype(int)
        row["PriceDiscountRatingCombo"] = (row["Discount"] * row["Rating"]) / (row["Price"] / 1000.0)
        row["PriceDiscountRatingCombo"] = row["PriceDiscountRatingCombo"].round(3)

        # Predict
        pred_label = model.predict(row)[0]
        pred_conf  = float(model.predict_proba(row).max(axis=1)[0])

        st.success(f"✅ Predicted Movement: **{pred_label}**")
        # st.info(f"Confidence: {pred_conf * 100:.2f}%")

        st.markdown("---")
        st.subheader("🧾 Input Summary")
        st.write(row)

st.markdown("""
---
Made with ❤️ for E-Commerce Sales Forecasting
""")
