import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from model_training import FEATURES, prepare_lead_time_data, train_and_evaluate

st.set_page_config(
    page_title="Factory Reallocation & Shipping Optimization",
    page_icon="📦",
    layout="wide",
)
st.title("📦 Factory Reallocation & Shipping Optimization")
st.caption("Nassau Candy Distributor | Shipping performance analytics and scenario planning")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "nassau_dataset.csv"

if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

try:
    data = pd.read_csv(DATA_PATH)
except Exception as exc:
    st.error(f"Could not read the dataset: {type(exc).__name__}: {exc}")
    st.stop()

required_columns = [
    "Order ID", "Order Date", "Ship Date", "Ship Mode", "Region",
    "Division", "Sales", "Units", "Gross Profit", "Cost",
]
missing_columns = [column for column in required_columns if column not in data.columns]
if missing_columns:
    st.error("Dataset is missing required columns: " + ", ".join(missing_columns))
    st.stop()

# Source-date parsing is explicit (day-month-year); never silently repair dates.
data["_order_date"] = pd.to_datetime(
    data["Order Date"].astype(str).str.strip(),
    format="%d-%m-%Y",
    errors="coerce",
)
data["_ship_date"] = pd.to_datetime(
    data["Ship Date"].astype(str).str.strip(),
    format="%d-%m-%Y",
    errors="coerce",
)
data["Observed Lead Time"] = (data["_ship_date"] - data["_order_date"]).dt.days

st.sidebar.header("Simulation & data-quality controls")
max_lead_days = st.sidebar.slider(
    "Maximum plausible lead time (days)",
    min_value=30,
    max_value=365,
    value=90,
    step=15,
    help=(
        "A transparent screening threshold, not a contractual delivery SLA. "
        "Adjust it only to match documented business expectations."
    ),
)

valid_rows, quality = prepare_lead_time_data(data, max_lead_days=max_lead_days)

# Top-level operational KPIs remain useful even when date data is invalid.
orders_count = data["Order ID"].nunique()
total_sales = pd.to_numeric(data["Sales"], errors="coerce").fillna(0).sum()
total_profit = pd.to_numeric(data["Gross Profit"], errors="coerce").fillna(0).sum()
total_units = pd.to_numeric(data["Units"], errors="coerce").fillna(0).sum()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Orders", f"{orders_count:,.0f}")
k2.metric("Sales", f"${total_sales:,.0f}")
k3.metric("Gross profit", f"${total_profit:,.0f}")
k4.metric("Units sold", f"{total_units:,.0f}")

st.divider()
st.header("📊 Operations & Trend Analysis")

trend_data = data.dropna(subset=["_order_date"]).copy()
trend_data["Sales"] = pd.to_numeric(trend_data["Sales"], errors="coerce").fillna(0)
trend_data["Gross Profit"] = pd.to_numeric(trend_data["Gross Profit"], errors="coerce").fillna(0)

if not trend_data.empty:
    monthly = (
        trend_data.set_index("_order_date")
        .resample("MS")
        .agg(
            Orders=("Order ID", "nunique"),
            Sales=("Sales", "sum"),
            Gross_Profit=("Gross Profit", "sum"),
        )
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Monthly order trend")
        st.line_chart(monthly[["Orders"]], use_container_width=True)
    with right:
        st.subheader("Monthly sales trend")
        st.line_chart(monthly[["Sales"]], use_container_width=True)

region_summary = (
    data.assign(
        Sales=pd.to_numeric(data["Sales"], errors="coerce").fillna(0),
        Gross_Profit=pd.to_numeric(data["Gross Profit"], errors="coerce").fillna(0),
        Units=pd.to_numeric(data["Units"], errors="coerce").fillna(0),
    )
    .groupby("Region", dropna=False)
    .agg(Orders=("Order ID", "nunique"), Sales=("Sales", "sum"), Gross_Profit=("Gross_Profit", "sum"))
    .sort_values("Sales", ascending=False)
)
division_summary = (
    data.assign(
        Sales=pd.to_numeric(data["Sales"], errors="coerce").fillna(0),
        Gross_Profit=pd.to_numeric(data["Gross Profit"], errors="coerce").fillna(0),
    )
    .groupby("Division", dropna=False)
    .agg(Sales=("Sales", "sum"), Gross_Profit=("Gross_Profit", "sum"))
    .sort_values("Gross_Profit", ascending=False)
)

left, right = st.columns(2)
with left:
    st.subheader("Sales by region")
    st.bar_chart(region_summary[["Sales"]], use_container_width=True)
with right:
    st.subheader("Gross profit by division")
    st.bar_chart(division_summary[["Gross_Profit"]], use_container_width=True)

st.subheader("💡 Business insights")
i1, i2, i3 = st.columns(3)
if not region_summary.empty:
    top_region = region_summary["Sales"].idxmax()
    low_region = region_summary["Sales"].idxmin()
    i1.metric("Top sales region", str(top_region), f"${region_summary.loc[top_region, 'Sales']:,.0f}")
    i2.metric("Lowest sales region", str(low_region), f"${region_summary.loc[low_region, 'Sales']:,.0f}")
if not division_summary.empty:
    top_division = division_summary["Gross_Profit"].idxmax()
    i3.metric("Top profit division", str(top_division), f"${division_summary.loc[top_division, 'Gross_Profit']:,.0f}")

if not region_summary.empty and not division_summary.empty:
    st.markdown(
        f"- **Regional focus:** {top_region} is the largest sales region in this dataset. "
        f"Review its service levels and cost-to-serve before expanding capacity.\n"
        f"- **Profit mix:** {top_division} contributes the highest recorded gross profit. "
        "Prioritize preserving its margin when considering network changes.\n"
        "- These are descriptive sales/profit observations; they do not prove that moving a factory or changing a ship mode will cause an improvement."
    )

st.divider()
st.header("🚚 Lead-time data quality & model validation")

q1, q2, q3, q4 = st.columns(4)
q1.metric("Rows in source", f"{quality['total_rows']:,}")
q2.metric("Rows passing filter", f"{quality['valid_rows']:,}")
q3.metric("Rows above threshold", f"{quality['over_threshold_rows']:,}")
q4.metric("Invalid date rows", f"{quality['invalid_date_rows']:,}")

if quality["observed_min_days"] is not None:
    st.write(
        f"Observed calculated lead-time range: **{quality['observed_min_days']:.0f}–"
        f"{quality['observed_max_days']:.0f} days** "
        f"(median **{quality['observed_median_days']:.0f} days**)."
    )

if quality["valid_rows"] < 10:
    st.error(
        f"Lead-time forecasts are disabled: only {quality['valid_rows']} records pass "
        f"the {max_lead_days}-day data-quality filter. The source dates produce lead times "
        "that are too large to treat as normal shipping durations."
    )
    st.warning(
        "The current CSV has order dates in 2024–2025 and ship dates in 2026–2030. "
        "Correct the source Order Date / Ship Date values using the original shipment records, "
        "then redeploy. The app deliberately does not guess or shift dates."
    )
else:
    with st.spinner("Training and validating the lead-time model on verified rows..."):
        try:
            @st.cache_resource(show_spinner=False)
            def cached_model(frame):
                return train_and_evaluate(frame)

            model, metrics, importances = cached_model(valid_rows)
            st.caption(
                f"Validation: {metrics['validation_method']} | "
                f"{metrics['n_valid_rows']:,} valid shipment rows"
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("Cross-validated R²", f"{metrics['random_forest']['r2']:.3f}")
            c2.metric("MAE", f"{metrics['random_forest']['mae']:.2f} days")
            c3.metric("RMSE", f"{metrics['random_forest']['rmse']:.2f} days")

            baseline_col, model_col = st.columns(2)
            baseline_col.metric("Baseline MAE", f"{metrics['baseline']['mae']:.2f} days")
            model_col.metric("Random Forest MAE", f"{metrics['random_forest']['mae']:.2f} days")

            if metrics["random_forest"]["r2"] < 0:
                st.warning("Cross-validated R² is below zero. This model is not yet reliable for operational commitments.")
            if not metrics["rf_beats_baseline"]:
                st.warning("The Random Forest does not outperform a median-only baseline on MAE. Treat its forecasts as exploratory.")
            else:
                st.success("The Random Forest improves on the median-only baseline in cross-validated MAE.")

            st.subheader("Most influential model features")
            st.bar_chart(importances.set_index("Feature")[["Importance"]], use_container_width=True)

            st.subheader("What-if shipping-mode comparison")
            current_mode = st.sidebar.selectbox("Current ship mode", sorted(valid_rows["Ship Mode"].astype(str).unique()))
            chosen_region = st.sidebar.selectbox("Destination region", sorted(valid_rows["Region"].astype(str).unique()))
            chosen_division = st.sidebar.selectbox("Product division", sorted(valid_rows["Division"].astype(str).unique()))
            options = sorted(valid_rows["Ship Mode"].astype(str).unique())
            scenarios = pd.DataFrame(
                [[mode, chosen_region, chosen_division] for mode in options],
                columns=FEATURES,
            )
            scenarios["Predicted Lead Time (days)"] = model.predict(scenarios)
            scenarios = scenarios.sort_values("Predicted Lead Time (days)")
            st.bar_chart(
                scenarios.set_index("Ship Mode")[["Predicted Lead Time (days)"]],
                use_container_width=True,
            )
            st.dataframe(scenarios, use_container_width=True, hide_index=True)

            best = scenarios.iloc[0]
            current = scenarios.loc[scenarios["Ship Mode"] == current_mode, "Predicted Lead Time (days)"].iloc[0]
            improvement = current - float(best["Predicted Lead Time (days)"])
            if improvement > 0.25:
                st.success(
                    f"Lead-time-only suggestion: compare **{best['Ship Mode']}** with the current "
                    f"**{current_mode}** option; the model estimates about {improvement:.1f} fewer days."
                )
            else:
                st.info("The model does not indicate a material lead-time improvement from changing ship mode for this scenario.")
            st.caption(
                "This comparison holds region and division fixed. It does not include freight cost, "
                "capacity, service constraints or customer-specific requirements."
            )
        except Exception as exc:
            st.error(f"Model validation/training failed: {type(exc).__name__}: {exc}")

st.divider()
st.header("🏭 Factory reallocation data requirements")
if "Factory" not in data.columns:
    st.info(
        "The current CSV does not contain a Factory field. This version can analyze sales/profit "
        "and compare shipping modes when valid lead-time data is supplied, but it cannot make "
        "defensible factory-reallocation recommendations yet."
    )
st.caption(
    "To optimize factory assignments, add verified origin factory, product-to-factory eligibility, "
    "factory capacity, production cost, freight cost, distance and service-level constraints. "
    "Without these fields the app will not fabricate factory moves or cost savings."
)
