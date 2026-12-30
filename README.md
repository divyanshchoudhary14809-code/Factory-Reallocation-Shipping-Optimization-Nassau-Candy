# Factory Reallocation & Shipping Optimization — Nassau Candy

## Project overview

This Streamlit application provides exploratory operational analytics for the Nassau Candy sample dataset, a lead-time data-quality check, a cross-validated shipping lead-time model when the source dates are valid, and what-if comparisons across available shipping modes.

## Important data-quality finding

The current `data/nassau_dataset.csv` contains 10,194 rows. Parsing the source dates as `DD-MM-YYYY` produces lead times between **904 and 1,642 days** because the order dates are in 2024–2025 while the ship dates are in 2026–2030.

Those values are not credible as ordinary shipment lead times. The application therefore does not load the older pickle files, train on these values, clip them, shift dates or make up replacements. It displays the data-quality issue and keeps the sales/profit analytics available. Lead-time forecasting is enabled only when at least 10 rows pass the configurable screening threshold (default: 90 days).

**Correct the dates from the original shipment records before using lead-time predictions.** The 90-day filter is a transparent screening default, not a contractual service-level standard.

## Dashboard features

- Operational KPIs: order count, sales, gross profit and units.
- Monthly order-volume and sales trends.
- Sales by region and gross profit by division.
- Lead-time data-quality diagnostics.
- 5-fold cross-validation (grouped by Order ID where possible) with R², MAE and RMSE.
- Comparison against a median-only baseline.
- Feature-importance visualization.
- What-if shipping-mode comparisons for a selected region and product division, when enough valid lead-time rows exist.

## Modeling approach

The model uses `Ship Mode`, `Region` and `Division` as predictors. Categorical values are one-hot encoded so arbitrary integer label codes are not treated as ordered quantities. A Random Forest is used; feature scaling is not required for tree-based models.

The app trains and caches the model from the current validated CSV data. It does not depend on the legacy `lead_time_model.pkl`, `label_encoders.pkl` or `feature_columns.pkl` files, avoiding misleading "model files not found" errors when a pickle is incompatible with the deployed library version.

Run training manually after correcting the CSV:

```bash
pip install -r requirements.txt
python model_training.py
```

Run the dashboard:

```bash
streamlit run app.py
```

## Factory optimization limitation

The current dataset does not contain a `Factory` column, factory capacity, production cost, freight cost, distance or product-to-factory eligibility. For that reason, the dashboard does not claim to optimize factory reallocation or estimate financial savings. It can compare shipping modes only, and even that requires valid lead-time history.

To support genuine factory reallocation, add verified origin-factory assignments, product/factory eligibility, capacity constraints, production and freight costs, distances and service-level requirements.

## Data fields

The dataset currently contains order identifiers/dates, ship dates, ship mode, customer/geographic fields, division, product, sales, units, gross profit and cost.
