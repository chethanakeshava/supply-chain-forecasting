import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import joblib
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent.parent

# ── Page config ────────────────────────────────────────────
st.set_page_config(
    page_title="Supply Chain Demand Forecasting",
    page_icon="📦",
    layout="wide"
)

# ── Load data and model ─────────────────────────────────────
@st.cache_data
def load_data():
    test  = pd.read_csv(BASE_DIR / 'data' / 'processed' / 'test_with_predictions.csv',
                        parse_dates=['Date'])
    train = pd.read_csv(BASE_DIR / 'data' / 'processed' / 'train.csv',
                        parse_dates=['Date'])
    full  = pd.read_csv(BASE_DIR / 'data' / 'processed' / 'features.csv',
                        parse_dates=['Date'])
    return train, test, full

@st.cache_resource
def load_model():
    model        = joblib.load(BASE_DIR / 'models' / 'xgb_model.pkl')
    feature_cols = joblib.load(BASE_DIR / 'models' / 'feature_columns.pkl')
    return model, feature_cols

train, test, full = load_data()
model, FEATURE_COLS = load_model()

# ── Add error columns ───────────────────────────────────────
test['error_pct'] = (
    (test['Units Sold'] - test['predicted']).abs() /
    test['Units Sold'].clip(lower=1)
) * 100
test['our_cost_row'] = (test['predicted'] - test['Units Sold']).apply(
    lambda e: e * 50 if e > 0 else abs(e) * 200
)
test['base_cost_row'] = (test['Demand Forecast'] - test['Units Sold']).apply(
    lambda e: e * 50 if e > 0 else abs(e) * 200
)
test['savings_row'] = test['base_cost_row'] - test['our_cost_row']

# ── Sidebar ─────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/box.png", width=60)
st.sidebar.title("Demand Forecasting")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", [
    "📊 Overview",
    "🔍 Forecast Explorer",
    "📉 Error Analysis",
    "💰 Business Impact",
    "🔮 Predict New"
])

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Dataset:** {len(full):,} rows")
st.sidebar.markdown(f"**Model MAPE:** 2.18%")
st.sidebar.markdown(f"**Cost Saved:** Rs 48L")

# ════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.title("📦 Supply Chain Demand Forecasting")
    st.markdown("XGBoost model predicting product-level demand across stores and regions.")
    st.markdown("---")

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model MAPE",       "2.18%",    "-22.54% vs baseline")
    col2.metric("Baseline MAPE",    "24.72%",   "existing forecast")
    col3.metric("Accuracy gain",    "11×",      "better than baseline")
    col4.metric("Cost saved",       "Rs 48L",   "77.2% reduction")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    # Monthly sales trend
    with col_a:
        st.subheader("Monthly units sold")
        monthly = full.groupby(
            full['Date'].dt.to_period('M'))['Units Sold'].sum().reset_index()
        monthly['Date'] = monthly['Date'].dt.to_timestamp()

        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(monthly['Date'], monthly['Units Sold'],
                linewidth=2, color='#378ADD')
        ax.fill_between(monthly['Date'], monthly['Units Sold'],
                        alpha=0.08, color='#378ADD')
        ax.set_xlabel('Month')
        ax.set_ylabel('Units')
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Sales by category
    with col_b:
        st.subheader("Units sold by category")
        cat_sales = full.groupby('Category')['Units Sold'].sum().sort_values()

        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.barh(cat_sales.index, cat_sales.values,
                color='#534AB7', alpha=0.85)
        ax.xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Sales by region
    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Units sold by region")
        reg_sales = full.groupby('Region')['Units Sold'].sum().sort_values()

        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.barh(reg_sales.index, reg_sales.values,
                color='#1D9E75', alpha=0.85)
        ax.xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_d:
        st.subheader("Avg units sold by season")
        season = full.groupby('Seasonality')['Units Sold'].mean().sort_values()

        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.barh(season.index, season.values, color='#EF9F27', alpha=0.85)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ════════════════════════════════════════════════════════════
# PAGE 2 — FORECAST EXPLORER
# ════════════════════════════════════════════════════════════
elif page == "🔍 Forecast Explorer":
    st.title("🔍 Forecast Explorer")
    st.markdown("Compare actual vs predicted demand for any store or category.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    stores     = sorted(test['Store ID'].unique())
    categories = ['All'] + sorted(test['Category'].unique())
    regions    = ['All'] + sorted(test['Region'].unique())

    selected_store    = col1.selectbox("Store",    stores)
    selected_category = col2.selectbox("Category", categories)
    selected_region   = col3.selectbox("Region",   regions)

    # Filter
    filtered = test[test['Store ID'] == selected_store].copy()
    if selected_category != 'All':
        filtered = filtered[filtered['Category'] == selected_category]
    if selected_region != 'All':
        filtered = filtered[filtered['Region'] == selected_region]

    filtered = filtered.sort_values('Date')

    if filtered.empty:
        st.warning("No data for this combination. Try different filters.")
    else:
        # Summary metrics
        store_mape = filtered['error_pct'].mean()
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows shown",   f"{len(filtered):,}")
        c2.metric("Store MAPE",   f"{store_mape:.2f}%")
        c3.metric("Avg daily demand", f"{filtered['Units Sold'].mean():.0f} units")

        # Actual vs predicted chart
        st.subheader(f"Actual vs predicted — {selected_store}")
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(filtered['Date'], filtered['Units Sold'],
                label='Actual', linewidth=2, color='#378ADD')
        ax.plot(filtered['Date'], filtered['predicted'],
                label='Predicted', linewidth=2,
                linestyle='--', color='#D85A30')
        ax.set_xlabel('Date')
        ax.set_ylabel('Units Sold')
        ax.legend()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Data table
        st.subheader("Detailed data")
        display_cols = ['Date','Store ID','Product ID','Category',
                        'Region','Units Sold','predicted','error_pct']
        display_cols = [c for c in display_cols if c in filtered.columns]
        st.dataframe(
            filtered[display_cols].rename(columns={
                'predicted' : 'Predicted',
                'error_pct' : 'Error %'
            }).style.format({
                'Predicted' : '{:.1f}',
                'Error %'   : '{:.2f}%'
            }),
            use_container_width=True
        )

# ════════════════════════════════════════════════════════════
# PAGE 3 — ERROR ANALYSIS
# ════════════════════════════════════════════════════════════
elif page == "📉 Error Analysis":
    st.title("📉 Error Analysis")
    st.markdown("Where does the model perform best and worst?")
    st.markdown("---")

    col1, col2 = st.columns(2)

    # MAPE by category
    with col1:
        st.subheader("MAPE by category")
        cat_mape = test.groupby('Category')['error_pct'].mean().sort_values()

        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ['#0F6E56' if v < 10 else '#EF9F27'
                  if v < 20 else '#E24B4A' for v in cat_mape.values]
        ax.barh(cat_mape.index, cat_mape.values, color=colors, alpha=0.85)
        ax.axvline(test['error_pct'].mean(), color='red',
                   linestyle='--', linewidth=1.5,
                   label=f'Overall {test["error_pct"].mean():.1f}%')
        ax.set_xlabel('MAPE %')
        ax.legend(fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # MAPE by region
    with col2:
        st.subheader("MAPE by region")
        reg_mape = test.groupby('Region')['error_pct'].mean().sort_values()

        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ['#0F6E56' if v < 10 else '#EF9F27'
                  if v < 20 else '#E24B4A' for v in reg_mape.values]
        ax.barh(reg_mape.index, reg_mape.values, color=colors, alpha=0.85)
        ax.axvline(test['error_pct'].mean(), color='red',
                   linestyle='--', linewidth=1.5,
                   label=f'Overall {test["error_pct"].mean():.1f}%')
        ax.set_xlabel('MAPE %')
        ax.legend(fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Worst performing products
    st.subheader("Top 10 hardest-to-forecast products")
    worst = (test.groupby(['Product ID','Category','Region'])['error_pct']
             .mean().reset_index()
             .sort_values('error_pct', ascending=False)
             .head(10))
    worst.columns = ['Product ID','Category','Region','MAPE %']
    worst['MAPE %'] = worst['MAPE %'].round(2)
    st.dataframe(worst, use_container_width=True)

    # Error distribution
    st.subheader("Error distribution")
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.hist(test['error_pct'].clip(0, 50), bins=50,
            color='#534AB7', alpha=0.8, edgecolor='white')
    ax.axvline(test['error_pct'].mean(), color='red',
               linestyle='--', linewidth=1.5,
               label=f'Mean MAPE: {test["error_pct"].mean():.2f}%')
    ax.set_xlabel('Error % per row')
    ax.set_ylabel('Count')
    ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════════════════════
# PAGE 4 — BUSINESS IMPACT
# ════════════════════════════════════════════════════════════
elif page == "💰 Business Impact":
    st.title("💰 Business Impact")
    st.markdown("Cost savings from switching to the XGBoost model.")
    st.markdown("---")

    # Adjustable cost assumptions
    st.subheader("Adjust cost assumptions")
    col1, col2 = st.columns(2)
    holding_cost  = col1.slider("Holding cost (Rs/unit)",
                                 10, 200, 50, step=10)
    stockout_cost = col2.slider("Stockout penalty (Rs/unit)",
                                 50, 500, 200, step=50)

    # Recalculate with slider values
    def calc_cost(y_true, y_pred, hold, stockout):
        errors    = np.array(y_pred) - np.array(y_true)
        overstock = errors[errors > 0].sum()
        understock= (-errors[errors < 0]).sum()
        return overstock * hold + understock * stockout

    our_cost  = calc_cost(test['Units Sold'], test['predicted'],
                          holding_cost, stockout_cost)
    base_cost = calc_cost(test['Units Sold'], test['Demand Forecast'],
                          holding_cost, stockout_cost)
    savings   = base_cost - our_cost

    # KPIs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baseline cost",  f"Rs {base_cost/100000:.1f}L")
    c2.metric("Model cost",     f"Rs {our_cost/100000:.1f}L")
    c3.metric("Total saved",    f"Rs {savings/100000:.1f}L",
              f"{savings/base_cost*100:.1f}% reduction")
    c4.metric("Overstock cut",  "90.4%",  "62K → 6K units")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    # Cost comparison chart
    with col_a:
        st.subheader("Total cost comparison")
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(['Existing\nForecast', 'XGBoost\nModel'],
                      [base_cost, our_cost],
                      color=['#E24B4A', '#0F6E56'], alpha=0.85, width=0.4)
        ax.bar_label(bars,
                     labels=[f'Rs {v/100000:.1f}L' for v in [base_cost, our_cost]],
                     padding=6, fontsize=11)
        ax.set_ylabel('Cost (Rs)')
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f'Rs {x/100000:.0f}L'))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Savings by category
    with col_b:
        st.subheader("Savings by category")
        test['savings_dynamic'] = (
            (test['Demand Forecast'] - test['Units Sold']).apply(
                lambda e: e*holding_cost if e>0 else abs(e)*stockout_cost
            ) -
            (test['predicted'] - test['Units Sold']).apply(
                lambda e: e*holding_cost if e>0 else abs(e)*stockout_cost
            )
        )
        cat_sav = test.groupby('Category')['savings_dynamic'].sum().sort_values()

        fig, ax = plt.subplots(figsize=(6, 4))
        colors  = ['#0F6E56' if v >= 0 else '#E24B4A' for v in cat_sav.values]
        ax.barh(cat_sav.index, cat_sav.values, color=colors, alpha=0.85)
        ax.xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f'Rs {x/100000:.0f}L'))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ════════════════════════════════════════════════════════════
# PAGE 5 — PREDICT NEW
# ════════════════════════════════════════════════════════════
elif page == "🔮 Predict New":
    st.title("🔮 Predict New Demand")
    st.markdown("Enter product details to get a demand forecast.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Product details")
        category   = st.selectbox("Category",
                        sorted(full['Category'].unique()))
        region     = st.selectbox("Region",
                        sorted(full['Region'].unique()))
        price      = st.number_input("Price (Rs)", 10.0, 5000.0, 100.0)
        discount   = st.slider("Discount %", 0, 50, 10)
        comp_price = st.number_input("Competitor Price (Rs)",
                                      10.0, 5000.0, 95.0)

    with col2:
        st.subheader("Inventory & context")
        inventory    = st.number_input("Current inventory level",
                                        0, 1000, 200)
        units_ordered= st.number_input("Units ordered", 0, 500, 50)
        promo        = st.selectbox("Promotion active?", [0, 1],
                                     format_func=lambda x: "Yes" if x else "No")
        weather      = st.selectbox("Weather",
                                     sorted(full['Weather Condition'].unique()))
        season       = st.selectbox("Season",
                                     sorted(full['Seasonality'].unique()))

    with col3:
        st.subheader("Date")
        import datetime
        pred_date = st.date_input("Forecast date",
                                   datetime.date(2024, 2, 1))

        # Historical context (use last known values as lag proxy)
        cat_avg = full[full['Category'] == category]['Units Sold'].mean()
        st.info(f"Historical avg for {category}: {cat_avg:.0f} units/day")

    st.markdown("---")

    if st.button("Generate Forecast", type="primary"):
        from sklearn.preprocessing import LabelEncoder

        # Build feature row
        cat_map     = {c: i for i, c in enumerate(
                            sorted(full['Category'].unique()))}
        reg_map     = {r: i for i, r in enumerate(
                            sorted(full['Region'].unique()))}
        weather_map = {w: i for i, w in enumerate(
                            sorted(full['Weather Condition'].unique()))}
        season_map  = {s: i for i, s in enumerate(
                            sorted(full['Seasonality'].unique()))}

        d = pd.Timestamp(pred_date)
        effective_price = price * (1 - discount / 100)

        input_row = {
            'year'            : d.year,
            'month'           : d.month,
            'day'             : d.day,
            'dayofweek'       : d.dayofweek,
            'weekofyear'      : d.isocalendar()[1],
            'quarter'         : d.quarter,
            'is_weekend'      : int(d.dayofweek in [5, 6]),
            'is_month_start'  : int(d.is_month_start),
            'is_month_end'    : int(d.is_month_end),
            'is_quarter_end'  : int(d.is_quarter_end),
            'lag_7'           : cat_avg,
            'lag_14'          : cat_avg,
            'lag_21'          : cat_avg,
            'lag_30'          : cat_avg,
            'rolling_mean_7'  : cat_avg,
            'rolling_mean_14' : cat_avg,
            'rolling_mean_30' : cat_avg,
            'rolling_std_7'   : cat_avg * 0.1,
            'rolling_std_14'  : cat_avg * 0.1,
            'rolling_std_30'  : cat_avg * 0.1,
            'rolling_max_7'   : cat_avg * 1.2,
            'rolling_max_14'  : cat_avg * 1.2,
            'rolling_max_30'  : cat_avg * 1.3,
            'Price'                      : price,
            'Discount'                   : discount,
            'effective_price'            : effective_price,
            'price_gap'                  : price - comp_price,
            'effective_price_gap'        : effective_price - comp_price,
            'is_cheaper_than_competitor' : int(effective_price < comp_price),
            'Inventory Level'            : inventory,
            'inventory_coverage_days'    : inventory / max(cat_avg, 1),
            'order_fill_rate'            : min(cat_avg / max(units_ordered, 1), 1),
            'Holiday/Promotion'          : promo,
            'Competitor Pricing'         : comp_price,
            'Category_enc'               : cat_map.get(category, 0),
            'Region_enc'                 : reg_map.get(region, 0),
            'Weather Condition_enc'      : weather_map.get(weather, 0),
            'Seasonality_enc'            : season_map.get(season, 0),
        }

        input_df   = pd.DataFrame([input_row])[FEATURE_COLS]
        prediction = model.predict(input_df)[0]

        # Show result
        st.success(f"### Predicted demand: {prediction:.0f} units")

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted demand",    f"{prediction:.0f} units")
        c2.metric("Current inventory",   f"{inventory} units")
        gap = inventory - prediction
        c3.metric("Inventory gap",
                  f"{abs(gap):.0f} units",
                  "Surplus" if gap > 0 else "⚠ Shortfall")

        if gap < 0:
            st.warning(f"⚠ Potential stockout — consider ordering "
                       f"{abs(gap):.0f} more units.")
        elif gap > prediction * 0.5:
            st.info(f"ℹ Inventory is high — consider reducing next order.")
        else:
            st.success("✓ Inventory level looks healthy for predicted demand.")