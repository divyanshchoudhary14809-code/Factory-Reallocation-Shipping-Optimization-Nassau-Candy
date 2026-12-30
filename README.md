# Factory Reallocation & Shipping Optimization — Nassau Candy

## What this dashboard does

This Streamlit project combines historical sales/profit analysis with an assumption-led factory/location scenario simulator:

- Monthly order and sales trends.
- Sales by region and gross profit by product division.
- Factory performance and factory-to-region shipment mix using a derived product-to-factory reference mapping.
- A what-if comparison of candidate factory locations for a selected product, customer region and shipping mode.
- Transparent distance and transit-time assumptions.
- Historical lead-time data-quality diagnostics.

## Important: source date limitation

The source file contains 10,194 rows. The recorded order dates are in 2024–2025, while recorded ship dates are in 2026–2030. The calculated date gaps are 904–1,642 days. This is a source-data artifact also noted in other public analyses of this same Nassau Candy dataset; it is not corrected by changing the date parser.

The app therefore does **not** train a historical lead-time ML model on those values, shift dates, clip them or invent replacement targets. The Data Quality tab shows the problem. Replace the date columns with verified shipment dates before enabling supervised lead-time prediction.

## Factory mapping and scenario assumptions

The raw CSV does not include a Factory field. The dashboard derives a working assignment from Product Name using `data/product_factory_mapping.csv`. Factory names and approximate coordinates are based on a publicly shared project example:

- Reference project: https://github.com/MattaNikhil/Nassau-Candy-Shipping-Analysis
- Reference app code: https://github.com/MattaNikhil/Nassau-Candy-Shipping-Analysis/blob/main/app.py

These assignments and coordinates are **not verified official Nassau Candy master data**. Confirm them with the business before using them operationally.

The scenario simulator estimates approximate transit days from:
- Straight-line distance between a factory coordinate and a representative region centre.
- A user-adjustable road-distance multiplier.
- A user-adjustable average road miles per day.
- An illustrative handling allowance for each ship mode.

This is a planning proxy, **not an ML prediction, carrier SLA, road-route ETA or cost optimizer**. It does not include factory capacity, product eligibility, production cost, freight cost, inventory or traffic. A suggested alternate factory is only a geographic candidate for review.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The historical model-training script remains guarded by date validation. It will stop rather than save a misleading model until verified lead-time values are available.

## Repository structure

```
app.py
model_training.py
scenario_engine.py
requirements.txt
data/
  nassau_dataset.csv
  product_factory_mapping.csv
  factory_locations.csv
```
