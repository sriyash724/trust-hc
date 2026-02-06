import streamlit as st
import matplotlib.pyplot as plt
from working import (
    get_hospitals, get_departments, get_items,
    get_daily_series
)
import pandas as pd
import math

st.set_page_config(layout="wide")
st.title("📊 Hospital Supply-Demand Dashboard")

# --- Section 1: Descriptive ---
st.header("1️⃣ Descriptive Analysis")

hospitals = get_hospitals()
selected_hospital = st.selectbox("Select Hospital", hospitals)

# Option to aggregate over all departments
departments = get_departments(selected_hospital)
selected_deps = st.multiselect(
    "Select Department(s)", options=departments, default=departments, help="Leave as is to view all departments combined"
)

items = []
for dep in selected_deps:
    items.extend(get_items(selected_hospital, dep))
items = sorted(set(items))

selected_item = st.selectbox("Select Item", items)
rolling_days = st.slider("Rolling Average Window (days)", 1, 30, 7)

# Aggregate over departments
df = None
for dep in selected_deps:
    df_dep = get_daily_series(selected_hospital, dep, selected_item)
    if df is None:
        df = df_dep
    else:
        df += df_dep  # Add supply/demand across departments

if df is not None and not df.empty:
    df_rolled = df.rolling(rolling_days, min_periods=1).mean()
    st.subheader(f"Supply vs Demand for `{selected_item}` (Rolling {rolling_days}d avg)")
    st.line_chart(df_rolled)
    st.dataframe(df.tail(10))
else:
    st.warning("No data available for this selection.")

# --- Section 2: Forecasting ---
st.header("2️⃣ Forecasting Tool")

if df is not None and not df.empty:
    remaining = max(int(df["Supply"].sum() - df["Demand"].sum()), 0)
    hist_avg = df["Demand"].mean()

    st.markdown(f"**Remaining Supply:** {remaining} units")
    st.markdown(f"**Historical Daily Demand (avg):** {hist_avg:.2f} units/day")

    roll_window = st.number_input("Rolling Window for Demand (days)", min_value=1, value=7)
    roll_avg = df["Demand"].rolling(roll_window, min_periods=1).mean().iloc[-1]

    st.markdown(f"**{roll_window}-day Avg Demand:** {roll_avg:.2f} units/day")

    future_demand = st.number_input("Expected Future Daily Demand", min_value=0.0, value=roll_avg, step=0.1)

    if future_demand > 0:
        days_to_out = remaining / future_demand
        days_to_out_ceil = math.ceil(days_to_out)
        runout_date = df.index[-1] + pd.Timedelta(days=days_to_out_ceil)
        st.success(f"🕒 Estimated days to stockout: **{days_to_out:.1f}** (≈ {days_to_out_ceil} days)")
        st.info(f"📅 Projected stockout date: **{runout_date.date()}**")
    else:
        st.error("Expected future demand must be greater than zero.")
