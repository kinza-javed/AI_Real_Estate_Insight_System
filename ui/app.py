import streamlit as st
import joblib
import numpy as np
import json
from pathlib import Path
import pandas as pd

st.set_page_config(page_title='AI Real Estate Insights', layout='wide')

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models'
DATA = ROOT / 'data' / 'cleaned_property.csv'

# Load artifacts
scaler = joblib.load(MODELS / 'scaler.pkl')
gbr = joblib.load(MODELS / 'gbr_regressor.pkl')
rf = joblib.load(MODELS / 'rf_classifier.pkl')
city_enc = joblib.load(MODELS / 'city_encoder.pkl') if (MODELS / 'city_encoder.pkl').exists() else None
pt_enc = joblib.load(MODELS / 'property_type_encoder.pkl') if (MODELS / 'property_type_encoder.pkl').exists() else None
purpose_enc = joblib.load(MODELS / 'purpose_encoder.pkl') if (MODELS / 'purpose_encoder.pkl').exists() else None

# Metrics
with open(MODELS / 'regression_metrics.json') as f:
    reg_metrics = json.load(f)
reg_r2 = reg_metrics.get('gbr', {}).get('r2', None)
importances = reg_metrics.get('importances', {})

with open(MODELS / 'classification_metrics.json') as f:
    clf_metrics = json.load(f)
rf_acc = clf_metrics.get('random_forest', {}).get('accuracy', None)

import altair as alt

# Style adjustments for better readability and interactive UI
st.markdown("""
<style>
    /* Page background and base font */
    html, body, [class*="css"]  {
        background-color: #e9f8f7 !important; /* light pastel teal */
        font-size: 20px !important;
        line-height: 1.6 !important;
    }

    /* Page container to create subtle card look */
    .reportview-container .main {
        background-color: transparent;
    }
    .stApp .block-container {
        padding-top: 1rem;
        padding-left: 1.5rem;
        padding-right: 1.5rem;
    }

    /* Larger headings */
    h1 { font-size: 36px !important; font-weight:700 }
    h2 { font-size: 26px !important; font-weight:700 }
    h3 { font-size: 20px !important; font-weight:600 }

    /* Metric value larger */
    .stMetric > div > div { font-size: 20px !important; }
    .stMetric > div > span { font-size: 14px !important; }

    /* Improve form label readability */
    label, .streamlit-expanderHeader { font-size: 18px !important; }

    /* Pills for selected options */
    .pill { display:inline-block; padding:8px 14px; border-radius:20px; margin:4px; background:#ffffff; color:#333; font-weight:600; box-shadow: 0 1px 3px rgba(0,0,0,0.06);}    
    .pill .ico { margin-right:8px; }
    .pill.active { background: linear-gradient(90deg,#0b7285,#2bc4c8); color:#fff; box-shadow:0 8px 20px rgba(11,114,133,0.14); }

    /* Buttons style fallback */
    .stButton>button { background: linear-gradient(90deg,#0b7285,#2bc4c8); color: #fff; border-radius:8px; padding: 6px 10px; }

    /* Header card */
    .header-card { background: linear-gradient(90deg,#ffffff,#e9f8f7); padding: 16px 20px; border-radius: 12px; box-shadow: 0 6px 20px rgba(46,61,73,0.06); display:flex; align-items:center; gap: 18px; min-height:88px; margin-top:12px; margin-bottom:12px; width:100%; box-sizing:border-box; position:relative; z-index:1000; overflow:visible }
    .header-icon { width:64px; height:64px; background: linear-gradient(180deg,#0b7285,#2bc4c8); border-radius:12px; display:flex; align-items:center; justify-content:center; color:#fff; font-size:30px; }
    .header-card .title { color:#053034; font-size:20px; font-weight:700; line-height:1.05; }
    .header-card .subtitle { color:#2a6b6a; font-size:13px; margin-top:6px }

    /* Ensure header text is visible on small screens */
    @media (max-width: 900px) {
        .header-card { flex-direction: row; gap:12px; align-items:center; }
        .header-card .title { font-size:18px }
        .header-icon { width:48px; height:48px; font-size:20px }
    }

    /* make sure the page container has enough top padding */
    .reportview-container .main .block-container { padding-top: 2rem !important; }

    .stApp { color-scheme: light }
</style>
""", unsafe_allow_html=True)

# Dataset stats
if DATA.exists():
    ds = pd.read_csv(DATA)
    dataset_size = ds.shape[0]
    cities_covered = ds['city'].nunique() if 'city' in ds.columns else 0
    # Add derived fields for analysis
    if 'price_per_sqft' not in ds.columns and 'area_sqft' in ds.columns:
        ds['price_per_sqft'] = ds['price'] / ds['area_sqft']
    # Basic cleaned sample for charts (limit size for performance)
    chart_ds = ds.sample(n=min(50000, len(ds)), random_state=42)
    city_price = ds.groupby('city')['price'].median().sort_values(ascending=False).head(20).reset_index()
    city_count = ds['city'].value_counts().head(20).reset_index().rename(columns={'index':'city','city':'count'})
else:
    ds = None
    chart_ds = None
    dataset_size = None
    cities_covered = None
    city_price = None
    city_count = None

# Header KPIs with icon and light background
st.markdown("<div class='header-card'>"
            "<div class='header-icon'>🏠</div>"
            "<div style='line-height:1;'>"
            "<div class='title'>AI Real Estate Insights System</div>"
            "<div class='subtitle'>Property Price Prediction & Affordability</div>"
            "</div>"
            "</div>", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
col1.metric('Dataset Size', f"{dataset_size:,}" if dataset_size else 'N/A')
col2.metric('Regression R²', f"{reg_r2:.3f}" if reg_r2 else 'N/A')
col3.metric('Cities Covered', f"{cities_covered}" if cities_covered else 'N/A')

# Tabs for organization
tab1, tab2, tab3 = st.tabs(["Price Prediction", "Feature Analysis", "About Project"])

feature_cols = ['area_sqft','bedrooms','bathrooms','age','dist_to_center_km','city_enc','property_type_enc','purpose_enc']

# Helper to encode
def encode_or_unknown(enc, val):
    if enc is None:
        return 0
    try:
        return int(enc.transform([val])[0])
    except Exception:
        if 'unknown' in enc.classes_:
            return int(enc.transform(['unknown'])[0])
        return 0

with tab1:
    st.header('Price Prediction')
    with st.form('predict_form'):
        left, right = st.columns([2,1])
        with left:
            city = st.selectbox('City', list(city_enc.classes_) if city_enc is not None else ['Unknown'])

            # Property type selection as a radio (works inside forms)
            st.write('**Property Type**')
            pt_options = list(pt_enc.classes_) if pt_enc is not None else ['House','Apartment','Plot']
            property_type = st.radio('Select property type', pt_options, index=0, horizontal=True) if hasattr(st, 'radio') else st.selectbox('Property Type', pt_options)

            # show pills to indicate selection (non-interactive visual only)
            pills_html = ''.join([f"<span class=\"pill {'active' if property_type==o else ''}\"><span class=\"ico\">{'🏠' if 'house' in o.lower() else '🏢' if 'apart' in o.lower() else '🧱'}</span>{o}</span>" for o in pt_options])
            st.markdown(pills_html, unsafe_allow_html=True)

            # Purpose selection
            st.write('**Purpose**')
            pur_options = list(purpose_enc.classes_) if purpose_enc is not None else ['For Sale','For Rent']
            purpose = st.radio('Select purpose', pur_options, index=0, horizontal=True) if hasattr(st, 'radio') else st.selectbox('Purpose', pur_options)
            pur_pills_html = ''.join([f"<span class=\"pill {'active' if purpose==o else ''}\"><span class=\"ico\">{'💰' if 'sale' in o.lower() else '🏷️'}</span>{o}</span>" for o in pur_options])
            st.markdown(pur_pills_html, unsafe_allow_html=True)

            area = st.number_input('Area (sq ft)', min_value=50.0, value=1000.0, step=50.0, help='Enter total area in square feet')
            bedrooms = st.number_input('Bedrooms', min_value=0, value=3)
            bathrooms = st.number_input('Bathrooms', min_value=0, value=2)
        with right:
            age = st.number_input('Property Age (years)', min_value=0, value=5)
            dist_to_center = st.number_input('Distance to City Center (km)', min_value=0.0, value=10.0)
            budget = st.number_input('Your Budget (PKR)', min_value=0.0, value=10000000.0, step=100000.0)
            st.markdown('---')
            st.write('Model: Gradient Boosting Regressor (price)')
            st.write(f"Affordability model accuracy: {rf_acc:.2%}" if rf_acc else '')

        submitted = st.form_submit_button('Predict Price & Check Affordability')

    if submitted:
        # Prepare input DF with named columns
        city_idx = encode_or_unknown(city_enc, city)
        pt_idx = encode_or_unknown(pt_enc, property_type)
        pur_idx = encode_or_unknown(purpose_enc, purpose)

        input_df = pd.DataFrame([{ 'area_sqft': area, 'bedrooms': bedrooms, 'bathrooms': bathrooms, 'age': age, 'dist_to_center_km': dist_to_center, 'city_enc': city_idx, 'property_type_enc': pt_idx, 'purpose_enc': pur_idx }])

        # Ensure columns order
        input_df = input_df[feature_cols]

        # Scale
        scaled = scaler.transform(input_df)

        # Predict
        pred_price = float(gbr.predict(scaled)[0])
        price_per_sqft = pred_price / area if area > 0 else 0

        # Affordability
        aff_prob = float(rf.predict_proba(scaled)[0][1]) if hasattr(rf, 'predict_proba') else None
        aff_pred = int(rf.predict(scaled)[0])

        # Display results
        left_res, right_res = st.columns([2,1])
        with left_res:
            st.markdown('### Predicted Price')
            st.markdown(f"<h2 style='color:#6a1b9a'>{format(pred_price,',.0f')} PKR</h2>", unsafe_allow_html=True)
            st.write(f"Price per sq ft: PKR {price_per_sqft:,.0f}/sq ft")
            if reg_r2 is not None:
                st.write(f"Model confidence (R²): **{reg_r2:.2f}**")
        with right_res:
            st.markdown('### Affordability')
            if aff_pred == 1:
                st.success('✅ Affordable')
            else:
                st.error('✖ Not Affordable')
            if aff_prob is not None:
                st.progress(int(aff_prob*100))
                st.write(f"Model probability: {aff_prob*100:.1f}%")
            pct = (pred_price / budget * 100) if budget>0 else 0
            if pct <= 100:
                st.info(f"Price vs Budget: {pct:.1f}% — Within Budget")
            else:
                st.warning(f"Price vs Budget: {pct:.1f}% — Over Budget by {format(pred_price - budget,',.0f')} PKR")

        # Feature importance quick view
        if importances:
            imp_series = pd.Series(importances)
            imp_series = imp_series.reindex(feature_cols).fillna(0)
            st.subheader('Feature Importance (model-level)')
            st.bar_chart(imp_series.sort_values(ascending=True))

with tab2:
    st.header('Feature Analysis')
    st.write('Top features from the regression model:')
    if importances:
        imp = pd.Series(importances).sort_values(ascending=False)
        st.table(imp.head(10).rename('importance'))
        st.bar_chart(imp)
    else:
        st.write('No importances available.')

    # Main visualization
    st.markdown('---')
    st.subheader('Price vs Area')
    if chart_ds is not None:
        scatter = alt.Chart(chart_ds).mark_circle(size=40, opacity=0.5).encode(
            x=alt.X('area_sqft', title='Area (sqft)'),
            y=alt.Y('price', title='Price (PKR)'),
            color=alt.Color('city:N', legend=None, scale=alt.Scale(range=['#0b7285','#2bc4c8','#7dd3c3','#99f6e4'])),
            tooltip=['city','price','area_sqft']
        ).interactive().properties(height=420)
        trend = alt.Chart(chart_ds).transform_regression('area_sqft','price', method='quad').mark_line(color='#045a57', size=2, opacity=0.9)
        st.altair_chart(scatter + trend, use_container_width=True)
    else:
        st.write('Dataset unavailable for charts.')

with tab3:
    st.header('About This Project')

    st.markdown('''
    **AI-Based Real Estate Insights System**

    This application predicts property prices and assesses affordability for listings across major cities in Pakistan. It is built as a simple, explainable tool for end users (buyers/sellers) and data practitioners.
    ''')

    st.subheader('Dataset & Preprocessing')
    st.markdown('''
    - **Source:** Zameen.com property listings (Property.csv). The dataset contains ~191k listings with attributes such as city, location, price, area (various units), bedrooms, bathrooms, lat/lon, property type, purpose, and listing date.
    - **Cleaning:** We parse and normalize `area` values (Kanal/Marla/sqft), coerce numeric fields, remove invalid rows (price/area <= 0), and trim extreme outliers by price-per-sqft.
    - **Derived features:** price_per_sqft, listing age (from `date_added`), and distance to city centroid (Haversine from lat/lon).
    ''')

    st.subheader('Modeling & Features')
    st.markdown('''
    - **Regression:** Gradient Boosting Regressor (GBR) used to predict price. A Linear model is also trained as a baseline.
    - **Classification:** Random Forest classifier to predict affordability (price below city median) with Logistic Regression as baseline.
    - **Key features:** area (sqft), bedrooms, bathrooms, age, distance to city center, city, property type, purpose. Feature importances are shown in the Feature Analysis tab.
    ''')

    st.subheader('Performance Summary')
    st.write('Regression metrics (GBR):')
    try:
        st.json(reg_metrics['gbr'])
    except Exception:
        st.write('No regression metrics available.')

    st.write('Classification metrics:')
    try:
        st.json(clf_metrics)
    except Exception:
        st.write('No classification metrics available.')

    st.subheader('How to interpret predictions')
    st.markdown('''
    - **Predicted Price:** Median estimate from the regression model. Use price-per-sqft for quick comparisons across properties.
    - **Model confidence:** R² (regression) and predicted probability (classification) give a sense of reliability—higher values mean more confident predictions.
    - **Affordability:** The app compares the predicted price with your input budget and shows percent difference and whether it is within budget.
    ''')

    st.subheader('Deployment & Reproducibility')
    st.markdown('''
    - To run locally: create a Python virtual environment, install requirements (`pip install -r requirements.txt`), and run `streamlit run ui/app.py`.
    - All artifacts (scaler, encoders, models, metrics) are saved in the `models/` folder for reproducibility.
    - To retrain: run `python src/data_preprocessing.py`, `python src/feature_engineering.py`, then `python src/train_regression.py` and `python src/train_classification.py`.
    ''')

    st.subheader('Limitations & Notes')
    st.markdown('''
    - The model learns from historical listings and may reflect market biases; use as guidance, not financial advice.
    - Accuracy depends on data quality and coverage for specific cities or property types.
    - For production deployment consider adding model monitoring and periodic retraining with fresh data.
    ''')

    st.subheader('Contact / Next Steps')
    st.markdown('''
    - If you'd like, I can add: a retrain button in the UI, downloadable model reports, or a simple REST endpoint for integration.
    - Tell me which features you want improved (e.g., finer area parsing, neighborhood-level features, hyperparameter tuning) and I'll prioritize them.
    ''')

# Footer
st.markdown('---')
st.write('Models and artifacts are stored in the `models/` folder. To retrain, run the training scripts in `src/`.')
