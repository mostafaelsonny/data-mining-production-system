"""
app/pages/3_Association_Recommendation.py
=========================================
Association Rules & Product Recommendation Dashboard
"""

import os
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
from src.association.recommendations import recommend_products

st.set_page_config(page_title="Product Recommendation System", page_icon="🛒", layout="wide")

st.title("🛒 Product Recommendation System")
st.markdown("Discover frequent market basket associations and get real-time cross-sell recommendations.")

tab1, tab2 = st.tabs(["🛍️ Interactive Recommender (New Cart Input)", "📈 Association Rules & Metrics"])

# Pre-populated popular items for demo selection
SAMPLE_ITEMS = [
    "WHITE HANGING HEART T-LIGHT HOLDER",
    "RED HANGING HEART T-LIGHT HOLDER",
    "HAND WARMER UNION JACK",
    "HAND WARMER RED POLKA DOT",
    "KNITTED UNION FLAG HOT WATER BOTTLE",
    "RED WOOLLY HOTTIE WHITE HEART.",
    "WHITE METAL LANTERN",
    "CREAM CUPID HEARTS COAT HANGER",
    "WOOD BLACK BOARD ANT WHITE FINISH",
    "COLOUR GLASS T-LIGHT HOLDER HANGING"
]

with tab1:
    st.subheader("Simulate Customer Shopping Cart")
    selected = st.multiselect(
        "Select one or more items currently in the customer's cart:",
        options=SAMPLE_ITEMS,
        default=["WHITE HANGING HEART T-LIGHT HOLDER"]
    )
    custom_item = st.text_input(
        "Optional: Add a custom or rare product name (to test Top Popularity Fallback):",
        value="",
        placeholder="e.g., RARE CUSTOM ITEM"
    )
    
    top_n = st.slider("Number of recommendations to return:", 1, 10, 5)
    
    if st.button("Generate Product Recommendations", use_container_width=True):
        cart_items = list(selected)
        if custom_item.strip():
            cart_items.append(custom_item.strip())
        if not cart_items:
            st.warning("Please select or enter at least one item to receive recommendations.")
        else:
            recs = recommend_products(cart_items, top_n=top_n)
            st.divider()
            if recs:
                st.success(f"🎯 Found {len(recs)} Recommended Products (Ranked by Lift & Confidence):")
                for idx, r in enumerate(recs, 1):
                    with st.container():
                        col_x, col_y, col_z = st.columns([3, 1, 1])
                        with col_x:
                            st.markdown(f"**{idx}. {r['recommended_item']}**")
                            st.caption(f"Rule: {r['based_on_rule']}")
                        with col_y:
                            st.metric("Lift Score", f"{r['lift']:.2f}")
                        with col_z:
                            st.metric("Confidence", f"{r['confidence']:.1%}")
                        st.divider()
            else:
                st.info("No strong association rules matched the selected combination.")

with tab2:
    st.subheader("Mined Association Rules Catalog")
    rules_path = os.path.join(PROJECT_ROOT, "models/association/association_rules.csv")
    if os.path.exists(rules_path):
        rules_df = pd.read_csv(rules_path)
        st.dataframe(rules_df[['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift']], use_container_width=True)
    else:
        st.info("Mined rules table will be available here after rule extraction (Day 4).")
        
    comp_csv = os.path.join(PROJECT_ROOT, "results/association/algorithm_comparison.csv")
    if os.path.exists(comp_csv):
        st.divider()
        st.markdown("**Algorithm Performance Comparison (Apriori vs. FP-Growth)**")
        st.dataframe(pd.read_csv(comp_csv), use_container_width=True)

    col_1, col_2 = st.columns(2)
    with col_1:
        plot_path = os.path.join(PROJECT_ROOT, "results/association/rules_scatter_plot.png")
        if os.path.exists(plot_path):
            st.markdown("**Rules Scatter Plot (Support vs. Confidence colored by Lift)**")
            st.image(plot_path, use_container_width=True)
        else:
            st.caption("Waiting for rules_scatter_plot.png")
    with col_2:
        comp_plot = os.path.join(PROJECT_ROOT, "results/association/algorithm_comparison.png")
        if os.path.exists(comp_plot):
            st.markdown("**Execution Time Comparison (Apriori vs. FP-Growth)**")
            st.image(comp_plot, use_container_width=True)

    top10_plot = os.path.join(PROJECT_ROOT, "results/association/top_10_products.png")
    if os.path.exists(top10_plot):
        st.divider()
        st.markdown("**Exploratory Analysis: Top 10 Most Frequently Purchased Products**")
        st.image(top10_plot, use_container_width=True)
