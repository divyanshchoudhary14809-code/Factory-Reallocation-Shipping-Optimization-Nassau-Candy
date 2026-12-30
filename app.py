from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from scenario_engine import (
    REGION_CENTERS,
    SHIP_MODE_BUFFERS,
    estimate_factory_options,
    load_factory_reference,
)

st.set_page_config(
    page_title="Factory Reallocation & Shipping Optimization",
    page_icon="📦",
    layout="wide",
)
st.title("📦 Factory Reallocation & Shipping Optimization")
st.caption("Nassau Candy Distributor | Historical operations + transparent what-if planning")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "nassau_dataset.csv"

if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

try:
    data = pd.read_csv(DATA_PATH)
    product_factory, factory_locations = load_factory_reference()
except Exception as exc:
    st.error(f"Could not load project data: {type(exc).__name__}: {exc}")
    st.stop()

required = [
    "Order ID", "Order Date", "Ship Date", "Ship Mode", "Region",
    "Division", "Product Name", "State/Province", "Sales", "Units",
    "Gross Profit", "Cost",
]
missing = [column for column in required if column not in data.columns]
if missing:
    st.error("Dataset is missing required columns: " + ", ".join(missing))
    st.stop()

# Parse the source's day-first dates, but do not rewrite the suspicious date values.
data["Order Date Parsed"] = pd.to_datetime(
    data["Order Date"].astype(str).str.strip(), format="%d-%m-%Y", errors="coerce"
)
data["Ship Date Parsed"] = pd.to_datetime(
    data["Ship Date"].astype(str).str.strip(), format="%d-%m-%Y", errors="coerce"
)
data["Recorded Date Gap (days)"] = (
    data["Ship Date Parsed"] - data["Order Date Parsed"]
).dt.days

# Factory is derived using the documented working product-to-factory reference map.
data["Factory"] = data["Product Name"].astype(str).str.strip().map(product_factory)
mapping_coverage = float(data["Factory"].notna().mean() * 100)
unmapped_products = sorted(data.loc[data["Factory"].isna(), "Product Name"].dropna().unique())

for column in ["Sales", "Units", "Gross Profit", "Cost"]:
    data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0)

# Aesthetics
CHART_TEMPLATE = "plotly_dark"

st.sidebar.header("Dashboard filters")
regions = sorted(data["Region"].dropna().unique())
divisions = sorted(data["Division"].dropna().unique())
ship_modes = sorted(data["Ship Mode"].dropna().unique())
selected_regions = st.sidebar.multiselect("Region", regions, default=regions)
selected_divisions = st.sidebar.multiselect("Division", divisions, default=divisions)
selected_modes = st.sidebar.multiselect("Ship mode", ship_modes, default=ship_modes)

filtered = data[
    data["Region"].isin(selected_regions)
    & data["Division"].isin(selected_divisions)
    & data["Ship Mode"].isin(selected_modes)
].copy()

if filtered.empty:
    st.warning("No records match the selected filters. Adjust the filters in the sidebar.")
    st.stop()

# Executive KPIs
order_count = filtered["Order ID"].nunique()
sales_total = filtered["Sales"].sum()
profit_total = filtered["Gross Profit"].sum()
profit_margin = (profit_total / sales_total * 100) if sales_total else 0.0
factory_count = filtered["Factory"].nunique()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Orders", f"{order_count:,.0f}")
c2.metric("Sales", f"${sales_total:,.0f}")
c3.metric("Gross profit", f"${profit_total:,.0f}")
c4.metric("Gross margin", f"{profit_margin:.1f}%")

tabs = st.tabs(["Executive overview", "Factory analysis", "Scenario simulator", "Data quality"])

with tabs[0]:
    st.subheader("Monthly order and sales trends")
    monthly_source = filtered.dropna(subset=["Order Date Parsed"]).copy()
    monthly = (
        monthly_source.set_index("Order Date Parsed")
        .resample("MS")
        .agg(
            Orders=("Order ID", "nunique"),
            Sales=("Sales", "sum"),
            Gross_Profit=("Gross Profit", "sum"),
        )
        .reset_index()
        .rename(columns={"Order Date Parsed": "Month"})
    )
    left, right = st.columns(2)
    with left:
        fig = px.line(monthly, x="Month", y="Orders", markers=True, title="Monthly orders", template=CHART_TEMPLATE)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.line(monthly, x="Month", y="Sales", markers=True, title="Monthly sales", template=CHART_TEMPLATE)
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    region_summary = (
        filtered.groupby("Region", as_index=False)
        .agg(Sales=("Sales", "sum"), Gross_Profit=("Gross Profit", "sum"), Orders=("Order ID", "nunique"))
        .sort_values("Sales", ascending=False)
    )
    division_summary = (
        filtered.groupby("Division", as_index=False)
        .agg(Sales=("Sales", "sum"), Gross_Profit=("Gross Profit", "sum"))
        .sort_values("Gross_Profit", ascending=False)
    )
    with left:
        fig = px.bar(region_summary, x="Region", y="Sales", title="Sales by region", template=CHART_TEMPLATE)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.bar(division_summary, x="Division", y="Gross_Profit", title="Gross profit by division", template=CHART_TEMPLATE)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Business insights")
    if not region_summary.empty and not division_summary.empty:
        best_region = region_summary.iloc[0]
        best_division = division_summary.iloc[0]
        i1, i2 = st.columns(2)
        i1.info(
            f"**Sales leader:** {best_region['Region']} generated ${best_region['Sales']:,.0f} "
            f"across {int(best_region['Orders']):,} orders in the filtered data."
        )
        i2.info(
            f"**Profit leader:** {best_division['Division']} generated "
            f"${best_division['Gross_Profit']:,.0f} gross profit."
        )
    st.caption("These are descriptive results from recorded transactions; they do not establish that factory changes caused the differences.")

with tabs[1]:
    st.subheader("Factory performance from product mapping")
    st.info(
        "Factory assignments are derived from a published project reference mapping, not a factory column in the raw CSV. "
        "Treat them as working assumptions and verify them with the business before operational use."
    )
    factory_summary = (
        filtered.dropna(subset=["Factory"])
        .groupby("Factory", as_index=False)
        .agg(
            Orders=("Order ID", "nunique"),
            Sales=("Sales", "sum"),
            Gross_Profit=("Gross Profit", "sum"),
            Units=("Units", "sum"),
            Products=("Product Name", "nunique"),
        )
        .sort_values("Gross_Profit", ascending=False)
    )
    l, r = st.columns(2)
    with l:
        fig = px.bar(factory_summary, x="Factory", y="Sales", title="Sales by assigned factory", template=CHART_TEMPLATE)
        fig.update_layout(xaxis_tickangle=-25)
        st.plotly_chart(fig, use_container_width=True)
    with r:
        fig = px.bar(factory_summary, x="Factory", y="Gross_Profit", title="Gross profit by assigned factory", template=CHART_TEMPLATE)
        fig.update_layout(xaxis_tickangle=-25)
        st.plotly_chart(fig, use_container_width=True)

    route_matrix = (
        filtered.dropna(subset=["Factory"])
        .pivot_table(index="Factory", columns="Region", values="Order ID", aggfunc="nunique", fill_value=0)
    )
    st.subheader("Factory-to-region shipment mix")
    fig = px.imshow(
        route_matrix,
        text_auto=True,
        aspect="auto",
        title="Order volume by assigned factory and customer region",
        labels={"x": "Region", "y": "Assigned factory", "color": "Orders"},
        template=CHART_TEMPLATE,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(factory_summary, use_container_width=True, hide_index=True)

    if unmapped_products:
        st.warning("Products without a factory reference: " + ", ".join(unmapped_products))
    else:
        st.success(f"Factory mapping covers {mapping_coverage:.1f}% of dataset rows ({len(data):,} rows).")

with tabs[2]:
    st.subheader("Geography-based factory scenario")
    st.caption(
        "This is an assumption-based planning simulator, not an ML prediction. "
        "It ranks factory locations by approximate distance to a representative region centre."
    )
    p1, p2, p3 = st.columns(3)
    with p1:
        product_options = sorted(product_factory.keys())
        selected_product = st.selectbox("Product", product_options)
    with p2:
        destination_region = st.selectbox("Customer region", regions)
    with p3:
        selected_mode = st.selectbox("Shipping mode", ship_modes)

    current_factory = product_factory.get(selected_product)
    buffer_days = SHIP_MODE_BUFFERS.get(selected_mode, 1.0)
    st.write(f"**Current mapped factory:** {current_factory}")
    st.caption(
        f"Illustrative mode handling allowance for {selected_mode}: {buffer_days:.2f} days. "
        "This is an editable planning assumption, not a carrier promise."
    )

    s1, s2 = st.columns(2)
    with s1:
        daily_miles = st.slider("Planning road miles per day", 200, 700, 500, 25)
    with s2:
        road_factor = st.slider("Road-distance multiplier", 1.00, 1.60, 1.25, 0.05)

    scenario = estimate_factory_options(
        destination_region=destination_region,
        ship_mode=selected_mode,
        locations=factory_locations,
        average_miles_per_day=daily_miles,
        road_distance_factor=road_factor,
    )
    scenario["Current assignment"] = scenario["Factory"].eq(current_factory)
    current_row = scenario.loc[scenario["Factory"] == current_factory]
    best_row = scenario.iloc[0]
    current_days = float(current_row.iloc[0]["Estimated Transit Days"]) if not current_row.empty else np.nan
    best_days = float(best_row["Estimated Transit Days"])
    days_saved = current_days - best_days if np.isfinite(current_days) else np.nan

    m1, m2, m3 = st.columns(3)
    m1.metric("Current assignment estimate", f"{current_days:.1f} days" if np.isfinite(current_days) else "Unavailable")
    m2.metric("Fastest location in scenario", str(best_row["Factory"]))
    m3.metric("Estimated difference", f"{days_saved:.1f} days" if np.isfinite(days_saved) else "Unavailable")

    if best_row["Factory"] != current_factory and np.isfinite(days_saved) and days_saved > 0.1:
        st.success(
            f"**Geographic candidate for review:** {best_row['Factory']} is estimated at "
            f"{days_saved:.1f} fewer transit days than the current mapped factory under these assumptions."
        )
    else:
        st.info("The current mapped factory is already the fastest location under the selected scenario assumptions.")

    st.subheader("Candidate factory comparison")
    show_columns = [
        "Rank", "Factory", "Straight-Line Miles", "Planning Road Miles",
        "Estimated Transit Days", "Current assignment",
    ]
    st.dataframe(
        scenario[show_columns].style.format({
            "Straight-Line Miles": "{:,.0f}",
            "Planning Road Miles": "{:,.0f}",
            "Estimated Transit Days": "{:.1f}",
        }),
        use_container_width=True,
        hide_index=True,
    )
    fig = px.bar(
        scenario.sort_values("Estimated Transit Days", ascending=True),
        x="Factory",
        y="Estimated Transit Days",
        color="Current assignment",
        title="Estimated transit days by candidate factory",
        template=CHART_TEMPLATE,
    )
    fig.update_layout(xaxis_tickangle=-25)
    st.plotly_chart(fig, use_container_width=True)

    destination = REGION_CENTERS[destination_region]
    fig = go.Figure()
    for _, row in scenario.iterrows():
        fig.add_trace(go.Scattergeo(
            lon=[row["Longitude"], destination["lon"]],
            lat=[row["Latitude"], destination["lat"]],
            mode="lines",
            line={"width": 1.5, "dash": "dot"},
            name=f"{row['Factory']} route",
            opacity=0.45,
        ))
    fig.add_trace(go.Scattergeo(
        lon=scenario["Longitude"],
        lat=scenario["Latitude"],
        text=scenario["Factory"],
        mode="markers+text",
        textposition="top center",
        marker={"size": 9},
        name="Factory locations",
    ))
    fig.add_trace(go.Scattergeo(
        lon=[destination["lon"]],
        lat=[destination["lat"]],
        text=[destination["label"]],
        mode="markers+text",
        textposition="bottom right",
        marker={"size": 13, "symbol": "star"},
        name="Approximate region centre",
    ))
    fig.update_layout(
        title="Factory locations and approximate region destination",
        template=CHART_TEMPLATE,
        geo={"scope": "usa", "showland": True, "landcolor": "rgb(35, 45, 58)", "subunitcolor": "rgb(90, 100, 115)"},
        height=520,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "This shortlist only compares approximate geography. It does not model factory capacity, "
        "product eligibility, production cost, freight tariffs, inventory, road traffic or service-level constraints. "
        "Do not transfer production based on this score alone."
    )

with tabs[3]:
    st.subheader("Historical lead-time data quality")
    date_rows = data.dropna(subset=["Order Date Parsed", "Ship Date Parsed", "Recorded Date Gap (days)"])
    if not date_rows.empty:
        gap = date_rows["Recorded Date Gap (days)"]
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Source rows", f"{len(data):,}")
        q2.metric("Rows with parseable dates", f"{len(date_rows):,}")
        q3.metric("Median recorded date gap", f"{gap.median():,.0f} days")
        q4.metric("Recorded gap range", f"{gap.min():,.0f}–{gap.max():,.0f} days")
        st.error(
            "The recorded date gap is not a plausible shipment lead-time target: the source places "
            f"orders between {date_rows['Order Date Parsed'].min():%Y-%m-%d} and "
            f"{date_rows['Order Date Parsed'].max():%Y-%m-%d}, while ship dates range from "
            f"{date_rows['Ship Date Parsed'].min():%Y-%m-%d} to "
            f"{date_rows['Ship Date Parsed'].max():%Y-%m-%d}."
        )
        st.bar_chart(gap.value_counts(bins=20).sort_index())
        st.warning(
            "Historical ML lead-time training remains disabled. The app does not shift dates, "
            "clip lead times, or train on fabricated labels. Replace the date columns with verified "
            "shipment dates to enable a defensible predictive model."
        )
    else:
        st.error("No valid order/ship date pairs could be parsed. Check the source date format.")

    st.subheader("Factory mapping coverage")
    st.metric("Rows mapped to a working factory reference", f"{int(data['Factory'].notna().sum()):,} / {len(data):,}")
    st.caption(
        "The raw CSV has no Factory column. The dashboard derives it from Product Name using "
        "data/product_factory_mapping.csv. The mapping and coordinates are public-example assumptions, "
        "not verified company master data."
    )

st.divider()
st.caption(
    "Source data: data/nassau_dataset.csv. Factory mapping and coordinates are included as working "
    "reference assumptions. Verify all assignments, coordinates, distance factors and handling allowances "
    "before using this demonstration for operational decisions."
)
