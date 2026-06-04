# Supply Chain Demand Forecasting
 
> Predicting product-level demand across stores and regions to eliminate stockouts and reduce overstock — using XGBoost with 38 engineered features.
 
---
 
## Results
 
| Metric | Value |
|---|---|
| **Model MAPE** | 2.18% |
| **Baseline MAPE** (existing forecast) | 24.72% |
| **Accuracy improvement** | 11× better than existing system |
| **Total cost saved** | Rs 48,15,921 (Rs 48 Lakhs) |
| **Cost reduction %** | 77.2% |
| **Overstock units reduced** | 62,042 → 5,971 (90.4% reduction) |
| **Understock units reduced** | 15,665 → 5,603 (64.2% reduction) |
 
---
 
## Problem Statement
 
> *"How many units should we stock next month to avoid stockouts and overstock across multiple stores, products, and regions?"*
 
Traditional demand forecasting at this company had a **24.72% MAPE** — meaning predictions were off by nearly 1 in 4 units on average. This caused two expensive problems:
 
- **Overstock** — excess inventory ties up capital and increases holding costs
- **Stockout** — lost sales when products run out before demand is met
This project builds a machine learning forecasting system that reduces forecast error by **22.54 percentage points**, directly translating to **Rs 48 lakhs** in inventory cost savings.
 
---
 
## Dataset
 
| Property | Detail |
|---|---|
| Rows | 73,100 |
| Columns | 15 |
| Date range | January 2022 – January 2024 |
| Stores | Multiple (Store IDs: S001–S00N) |
| Products | Multiple (Product IDs: P0001–P000N) |
 
**Features in raw data:**
 
`Date` `Store ID` `Product ID` `Category` `Region` `Inventory Level` `Units Sold` `Units Ordered` `Demand Forecast` `Price` `Discount` `Weather Condition` `Holiday/Promotion` `Competitor Pricing` `Seasonality`
 
---
 
## Project Structure
```
supply-chain-forecasting/
│
├── notebooks/
│   ├── EDA.ipynb                       ← 10 business charts + insights
│   ├── feature_engineering.ipynb       ← 38 features engineered
│   ├── xgboost_model.ipynb             ← model training + evaluation
│   └── business_impact.ipynb           ← cost savings analysis
│
├── app/
│   └── streamlit_app.py                ← interactive 5-page dashboard
│
├── models/
│   ├── xgb_model.pkl                   ← trained XGBoost model
│   └── feature_columns.pkl             ← feature list for inference
│
├── reports/
│   ├── 01_monthly_trend.png
│   ├── 02_category_sales.png
│   ├── 03_region_sales.png
│   ├── 04_promo_impact.png
│   ├── 05_discount_sales.png
│   ├── 06_competitor_pricing.png
│   ├── 07_forecast_accuracy.png
│   ├── 08_seasonality.png
│   ├── 09_weather_impact.png
│   ├── 10_stockout_heatmap.png
│   ├── 11_correlation_matrix.png
│   ├── 12_feature_importance_preview.png
│   ├── 13_actual_vs_predicted.png
│   ├── 14_feature_importance_xgb.png
│   ├── 15_mape_breakdown.png
│   ├── 16_cost_comparison.png
│   ├── 17_mape_comparison.png
│   ├── 18_cost_breakdown.png
│   ├── 19_savings_by_category.png
│   └── 20_savings_by_region.png
│
├── data/
│   ├── raw/
│   │   └── supply_chain_data.csv       ← original dataset (gitignored)
│   └── processed/
│       ├── cleaned.csv                 ← after null handling (gitignored)
│       ├── features.csv                ← with all 38 features (gitignored)
│       ├── train.csv                   ← 2022–2023 (gitignored)
│       ├── test.csv                    ← 2023–2024 (gitignored)
│       └── test_with_predictions.csv   ← model output (gitignored)
│
├── requirements.txt
├── .gitignore
└── README.md
```
---
 
## Methodology
 
### Phase 1 — Exploratory Data Analysis
Analysed 73,100 rows across stores, products, categories, and regions. Key findings:
- Identified existing `Demand Forecast` column had **24.72% MAPE** — the baseline to beat
- Found stockout risk varied significantly across region × category combinations
- Promotion events showed measurable uplift in units sold
- Competitor pricing gaps identified across all product categories
### Phase 2 — Feature Engineering
Built **38 features** from 15 raw columns across 5 groups:
 
| Group | Features | Examples |
|---|---|---|
| Time | 10 | month, quarter, is_weekend, is_month_end |
| Lag | 4 | lag_7, lag_14, lag_21, lag_30 |
| Rolling window | 9 | rolling_mean_7, rolling_std_14, rolling_max_30 |
| Price | 6 | effective_price, price_gap, is_cheaper_than_competitor |
| Inventory | 3 | inventory_coverage_days, stockout_risk, order_fill_rate |
| External | 2 | Holiday/Promotion, Competitor Pricing |
| Encoded | 4 | Category_enc, Region_enc, Weather_enc, Seasonality_enc |
 
> Critical: data was sorted by `Store ID → Product ID → Date` before lag features were created to prevent data leakage.
 
### Phase 3 — Model Training
 
**Train/test split** — time-based (never random for time series):
- Train: January 2022 – September 2023 (60,473 rows)
- Test: October 2023 – January 2024 (9,267 rows)
**Model: XGBoost Regressor**
```
n_estimators     = 500
learning_rate    = 0.05
max_depth        = 6
subsample        = 0.8
colsample_bytree = 0.8
min_child_weight = 5
```
 
**Results on test set:**
 
| Metric | Baseline | XGBoost |
|---|---|---|
| MAPE | 24.72% | **2.18%** |
| Improvement | — | 22.54 percentage points |
| vs industry benchmark (15%) | Fails | Beats by 12.82 points |
 
### Phase 4 — Business Impact
 
Cost assumptions:
- Holding cost (overstock): Rs 50 per unit per month
- Stockout penalty (understock): Rs 200 per unit lost sale
| | Existing Forecast | XGBoost Model | Reduction |
|---|---|---|---|
| Overstock units | 62,042 | 5,971 | **90.4%** |
| Understock units | 15,665 | 5,603 | **64.2%** |
| Total inventory cost | Rs 62.4L | Rs 14.2L | **77.2%** |
| **Cost saved** | — | — | **Rs 48.2L** |

 ## Streamlit Dashboard

Interactive 5-page dashboard built with Streamlit for non-technical stakeholders.

| Page | What it shows |
|---|---|
| Overview | KPI cards + monthly trend, category, region, season charts |
| Forecast Explorer | Filter by store/category/region — actual vs predicted chart |
| Error Analysis | MAPE by category and region, worst products, error distribution |
| Business Impact | Adjustable cost sliders — live cost savings recalculation |
| Predict New | Enter any product details and get a live demand prediction |


---
 
## Tech Stack
 
| Tool | Purpose |
|---|---|
| Python 3.10 | Core language |
| Pandas | Data wrangling |
| NumPy | Numerical operations |
| Scikit-learn | Label encoding, RandomForest preview |
| XGBoost | Main forecasting model |
| Matplotlib | All charts and visualisations |
| Seaborn | Heatmaps and correlation plots |
| Joblib | Model serialisation |
 
---
 
## How to Run
 
```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/supply-chain-forecasting.git
cd supply-chain-forecasting
 
# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
 
# 3. Install dependencies
pip install -r requirements.txt
 
# 4. Add your dataset
# Place supply_chain_data.csv in the project root
 
# 5. Run notebooks in order
jupyter notebook
# → 01_EDA.ipynb
# → 02_feature_engineering.ipynb
# → 03_xgboost_model.ipynb
# → 04_business_impact.ipynb

# 6. Launch dashboard
streamlit run streamlit_app.py
```
 
---
 
## Key Takeaways
 
1. **Lag features were the most important predictors** — what sold 7 and 14 days ago is the strongest signal for what will sell tomorrow
2. **Competitor pricing gap** emerged as a significant feature — when we are cheaper than competitors, demand is measurably higher
3. **Existing forecast had systematic bias** — it consistently over-predicted demand, causing chronic overstock
4. **Time-based splitting is critical** — random splits on time series data cause data leakage and artificially inflate model scores
5. **Business framing matters** — a 2.18% MAPE number alone is abstract; translating it to Rs 48L in savings makes it immediately actionable for business stakeholders
---
 
## Author
 
**Chethana Keshava Shettigar**
- LinkedIn: [linkedin.com/in/chethanakeshava](https://www.linkedin.com/in/chethana-keshava-48355b29b/)
- GitHub: [github.com/chethanakeshava](https://github.com/chethanakeshava)
- Email: chethanakeshava14@gmail.com
---
