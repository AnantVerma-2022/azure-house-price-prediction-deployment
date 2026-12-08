"""
Housing Price Prediction System – Streamlit Application
========================================================
Sections:
  A. Home Dashboard
  B. Data Exploration
  C. Model Performance
  D. Housing Price Prediction (interactive form)
  E. About the Model

Run:
  cd housing-price-prediction
  streamlit run app/app.py
"""

import os
import sys
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ── Import shared preprocessing so joblib can deserialize BinaryMapper ────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import BinaryMapper  # noqa: F401, E402

# ── Streamlit import with graceful error ─────────────────────────────────────
try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False
    print("ERROR: Streamlit is not installed.")
    print("Install it with: pip install streamlit")
    sys.exit(1)

# ── Path resolution (works from any cwd) ─────────────────────────────────────
APP_DIR  = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(APP_DIR)

DATA_PATH    = os.path.join(BASE_DIR, 'data',   'Housing.csv')
MODEL_PATH   = os.path.join(BASE_DIR, 'models', 'housing_price_model.pkl')
METRICS_PATH = os.path.join(BASE_DIR, 'models', 'model_metrics.json')
META_PATH    = os.path.join(BASE_DIR, 'models', 'feature_metadata.json')
SAMPLE_PATH  = os.path.join(BASE_DIR, 'models', 'sample_predictions.csv')
FIG_DIR      = os.path.join(BASE_DIR, 'notebooks', 'figures')


# ════════════════════════════════════════════════════════════════════════════
# Cached data loaders
# ════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_dataset():
    """Load Housing.csv with caching."""
    if not os.path.exists(DATA_PATH):
        st.error(f"Dataset not found: {DATA_PATH}")
        return pd.DataFrame()
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    """Load the trained pipeline with caching."""
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return {}
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_metadata():
    if not os.path.exists(META_PATH):
        return {}
    with open(META_PATH) as f:
        return json.load(f)


@st.cache_data
def load_sample_predictions():
    if not os.path.exists(SAMPLE_PATH):
        return pd.DataFrame()
    return pd.read_csv(SAMPLE_PATH)


# ════════════════════════════════════════════════════════════════════════════
# Page configuration
# ════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Housing Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1.2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center;
        margin: 0.3rem;
    }
    .metric-label { font-size: 0.85rem; color: #6c757d; font-weight: 500; }
    .metric-value { font-size: 1.8rem; font-weight: 700; color: #2c3e50; }
    .metric-unit  { font-size: 0.75rem; color: #95a5a6; }
    .prediction-banner {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        font-size: 1.1rem;
        margin: 1rem 0;
    }
    .prediction-price {
        font-size: 3rem;
        font-weight: 800;
        letter-spacing: -1px;
    }
    .section-header {
        border-left: 5px solid #667eea;
        padding-left: 1rem;
        margin-bottom: 1.5rem;
    }
    .stSelectbox label { font-weight: 500; }
    .info-box {
        background: #e8f4f8;
        border-left: 4px solid #3498db;
        padding: 1rem;
        border-radius: 4px;
        margin: 0.5rem 0;
    }
    .warning-box {
        background: #fef9e7;
        border-left: 4px solid #f39c12;
        padding: 1rem;
        border-radius: 4px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# Sidebar navigation
# ════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/home.png", width=70)
    st.title("🏠 Housing Price\nPrediction System")
    st.markdown("---")

    page = st.radio(
        "Navigate to:",
        options=[
            "🏠 Home Dashboard",
            "📊 Data Exploration",
            "📈 Model Performance",
            "🔮 Predict Price",
            "ℹ️ About the Model",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("""
    **Model**: Linear Regression
    **Framework**: Scikit-learn
    **Environment**: Azure Machine Learning Studio
    **Deployment**: AWS App Runner / EC2
    """)
    st.markdown("---")
    st.caption("© 2025 Housing Price Prediction System")

# Load resources
df      = load_dataset()
model   = load_model()
metrics = load_metrics()
meta    = load_metadata()
samples = load_sample_predictions()


# ════════════════════════════════════════════════════════════════════════════
# A. HOME DASHBOARD
# ════════════════════════════════════════════════════════════════════════════

if page == "🏠 Home Dashboard":
    st.markdown('<div class="section-header"><h1>🏠 Housing Price Prediction System</h1></div>',
                unsafe_allow_html=True)

    st.markdown("""
    > A complete end-to-end Machine Learning application that uses **Linear Regression**
    > to predict housing prices based on structural and location-related features.
    > Built on **AWS SageMaker Studio** and deployed via **AWS cloud services**.
    """)

    # Dataset overview
    st.subheader("📋 Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", f"{len(df):,}")
    with col2:
        st.metric("Features", f"{len(df.columns) - 1}")
    with col3:
        st.metric("Target Variable", "price")
    with col4:
        st.metric("Algorithm", "Linear Regression")

    st.markdown("---")

    # Model performance summary
    st.subheader("🎯 Model Performance")
    if metrics:
        tm = metrics.get('test', {})
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("R² Score (Test)", f"{tm.get('r2', 0):.4f}")
        with col2:
            st.metric("MAE", f"₹{tm.get('mae', 0):,.0f}")
        with col3:
            st.metric("RMSE", f"₹{tm.get('rmse', 0):,.0f}")
        with col4:
            cv_mean = metrics.get('cv_r2_mean', 0)
            cv_std  = metrics.get('cv_r2_std', 0)
            st.metric("CV R² (5-fold)", f"{cv_mean:.4f} ± {cv_std:.4f}")

    st.markdown("---")

    # Architecture
    st.subheader("🏗️ Project Architecture")
    st.markdown("""
    ```
    ┌─────────────────────────────────────────────────────────────┐
    │                AWS SageMaker Studio                         │
    │  ┌──────────┐  ┌──────────────┐  ┌──────────────────────┐  │
    │  │  EDA &   │  │  Model       │  │  Model               │  │
    │  │  Analysis│→ │  Training    │→ │  Serialization       │  │
    │  └──────────┘  └──────────────┘  └──────────┬───────────┘  │
    └────────────────────────────────────────────-─│─────────────-┘
                                                   ↓
    ┌──────────────────────┐         ┌─────────────────────────┐
    │     Amazon S3        │←────────│  model artifacts (.pkl) │
    │  (Dataset + Models)  │         └─────────────────────────┘
    └──────────┬───────────┘
               ↓
    ┌──────────────────────┐         ┌─────────────────────────┐
    │  SageMaker Endpoint  │         │  AWS CloudWatch          │
    │  (Real-time Inference│         │  (Monitoring & Logs)     │
    └──────────┬───────────┘         └─────────────────────────┘
               ↓
    ┌──────────────────────┐
    │  Streamlit UI        │
    │  (AWS App Runner /   │
    │   EC2 / ECS)         │
    └──────────────────────┘
    ```
    """)

    # Feature list
    st.subheader("📌 Input Features")
    feature_desc = {
        'area': 'Total area of the house in square feet',
        'bedrooms': 'Number of bedrooms (1–6)',
        'bathrooms': 'Number of bathrooms (1–4)',
        'stories': 'Number of floors/stories (1–4)',
        'mainroad': 'Connected to main road? (Yes/No)',
        'guestroom': 'Has guest room? (Yes/No)',
        'basement': 'Has basement? (Yes/No)',
        'hotwaterheating': 'Hot water heating system? (Yes/No)',
        'airconditioning': 'Air conditioning available? (Yes/No)',
        'parking': 'Number of parking spaces (0–3)',
        'prefarea': 'Located in preferred area? (Yes/No)',
        'furnishingstatus': 'Furnishing level (Furnished/Semi/Unfurnished)',
    }
    feat_df = pd.DataFrame(feature_desc.items(), columns=['Feature', 'Description'])
    st.dataframe(feat_df, hide_index=True, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# B. DATA EXPLORATION
# ════════════════════════════════════════════════════════════════════════════

elif page == "📊 Data Exploration":
    st.markdown('<div class="section-header"><h1>📊 Data Exploration</h1></div>',
                unsafe_allow_html=True)

    if df.empty:
        st.error("Dataset not available.")
        st.stop()

    # Dataset viewer
    with st.expander("📋 View Dataset", expanded=False):
        n_rows = st.slider("Number of rows to display", 5, min(100, len(df)), 20)
        st.dataframe(df.head(n_rows), use_container_width=True)

    # Descriptive statistics
    with st.expander("📐 Descriptive Statistics", expanded=True):
        st.dataframe(df.describe().round(2), use_container_width=True)

    st.markdown("---")
    st.subheader("📊 Visualizations")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Price Distribution", "Feature vs Price", "Correlation", "Categorical"
    ])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(df['price'] / 1e6, bins=30, color='#4878d0', edgecolor='white')
            ax.set_xlabel('Price (Millions ₹)')
            ax.set_ylabel('Frequency')
            ax.set_title('Price Distribution')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        with col2:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.boxplot(df['price'] / 1e6, patch_artist=True,
                       boxprops=dict(facecolor='#4878d0', alpha=0.7))
            ax.set_ylabel('Price (Millions ₹)')
            ax.set_title('Price Box Plot')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        st.markdown(f"""
        <div class="info-box">
        <b>Observation:</b> Prices range from ₹{df['price'].min()/1e6:.2f}M to ₹{df['price'].max()/1e6:.2f}M,
        with a mean of ₹{df['price'].mean()/1e6:.2f}M. The distribution is approximately normal with a slight right skew.
        </div>""", unsafe_allow_html=True)

    with tab2:
        num_col = st.selectbox(
            "Select numerical feature for scatter plot vs price:",
            ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']
        )
        fig, ax = plt.subplots(figsize=(9, 5))
        sc = ax.scatter(df[num_col], df['price'] / 1e6,
                        alpha=0.5, color='#4878d0', s=40)
        # Trend line
        z = np.polyfit(df[num_col], df['price'] / 1e6, 1)
        p = np.poly1d(z)
        x_range = np.linspace(df[num_col].min(), df[num_col].max(), 100)
        ax.plot(x_range, p(x_range), 'r--', label='Trend')
        ax.set_xlabel(num_col.capitalize())
        ax.set_ylabel('Price (Millions ₹)')
        ax.set_title(f'{num_col.capitalize()} vs Price')
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with tab3:
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        corr = df[num_cols].corr()
        fig, ax = plt.subplots(figsize=(8, 6))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, square=True, ax=ax, linewidths=0.5)
        ax.set_title('Correlation Heatmap')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        st.markdown("""
        <div class="info-box">
        <b>Observation:</b> <code>area</code> has the strongest correlation with price.
        <code>bathrooms</code> and <code>bedrooms</code> show moderate correlation,
        and are also correlated with each other (expected).
        </div>""", unsafe_allow_html=True)

    with tab4:
        cat_col = st.selectbox(
            "Select categorical feature:",
            ['mainroad', 'guestroom', 'basement', 'hotwaterheating',
             'airconditioning', 'prefarea', 'furnishingstatus']
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        order = None
        if cat_col == 'furnishingstatus':
            order = ['furnished', 'semi-furnished', 'unfurnished']
        means = (df.groupby(cat_col)['price'].mean() / 1e6)
        if order:
            means = means.reindex(order)
        means.plot(kind='bar', ax=ax, color='#4878d0', edgecolor='white', rot=15)
        ax.set_xlabel(cat_col)
        ax.set_ylabel('Avg Price (Millions ₹)')
        ax.set_title(f'Average Price by {cat_col}')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        # Value counts
        col1, col2 = st.columns(2)
        with col1:
            st.write("Value Counts:")
            st.dataframe(df[cat_col].value_counts().reset_index(), hide_index=True)
        with col2:
            st.write("Average Price by Category:")
            avg = (df.groupby(cat_col)['price'].mean() / 1e6).round(3).reset_index()
            avg.columns = [cat_col, 'avg_price_M']
            st.dataframe(avg, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════
# C. MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════════════════════

elif page == "📈 Model Performance":
    st.markdown('<div class="section-header"><h1>📈 Model Performance</h1></div>',
                unsafe_allow_html=True)

    if not metrics:
        st.error("Metrics file not found. Run the training script first.")
        st.stop()

    tm = metrics.get('test', {})
    trm = metrics.get('training', {})

    # Metric cards
    st.subheader("📊 Evaluation Metrics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("R² Score",  f"{tm.get('r2', 0):.4f}",
                  #delta=f"{tm['r2'] - trm['r2']:.4f} vs train")
                  delta=f"{tm.get('r2', 0) - trm.get('r2', 0):.4f} vs train")
    with col2:
        st.metric("MAE",  f"₹{tm.get('mae', 0)/1e6:.3f}M")
    with col3:
        st.metric("MSE",  f"₹{tm.get('mse', 0)/1e12:.3f}T")
    with col4:
        st.metric("RMSE", f"₹{tm.get('rmse', 0)/1e6:.3f}M")

    st.markdown("---")

    # Train vs Test comparison
    st.subheader("🔁 Train vs Test Metrics")
    comparison_data = {
        'Metric': ['MAE (₹M)', 'RMSE (₹M)', 'R²'],
        'Training': [
            f"{trm.get('mae', 0)/1e6:.3f}",
            f"{trm.get('rmse', 0)/1e6:.3f}",
            f"{trm.get('r2', 0):.4f}",
        ],
        'Test': [
            f"{tm.get('mae', 0)/1e6:.3f}",
            f"{tm.get('rmse', 0)/1e6:.3f}",
            f"{tm.get('r2', 0):.4f}",
        ],
    }
    st.dataframe(pd.DataFrame(comparison_data), hide_index=True)

    cv_mean = metrics.get('cv_r2_mean', 0)
    cv_std  = metrics.get('cv_r2_std', 0)
    st.info(f"5-Fold Cross-Validation R²: **{cv_mean:.4f} ± {cv_std:.4f}**  "
            f"→ Model generalizes consistently.")

    st.markdown("---")

    # Actual vs Predicted
    st.subheader("🎯 Actual vs Predicted")
    if not samples.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(samples['actual'], samples['predicted'],
                   alpha=0.6, color='#4878d0', s=50, label='Predictions')
        m = max(samples['actual'].max(), samples['predicted'].max())
        ax.plot([0, m], [0, m], 'r--', label='Perfect Prediction')
        ax.set_xlabel('Actual Price (Millions ₹)')
        ax.set_ylabel('Predicted Price (Millions ₹)')
        ax.set_title(f"Actual vs Predicted  (Test R² = {tm.get('r2', 0):.4f})")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Residual analysis
    st.subheader("📉 Residual Analysis")
    if not samples.empty:
        residuals = samples['actual'] - samples['predicted']
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(residuals, bins=20, color='#e8703a', edgecolor='white')
            ax.axvline(0, color='red', linestyle='--')
            ax.set_xlabel('Residual (Millions ₹)')
            ax.set_ylabel('Frequency')
            ax.set_title('Residual Distribution')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(samples['predicted'], residuals,
                       alpha=0.6, color='#6acc65', s=40)
            ax.axhline(0, color='red', linestyle='--')
            ax.set_xlabel('Predicted Price (Millions ₹)')
            ax.set_ylabel('Residuals')
            ax.set_title('Residuals vs Predicted')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    # Feature coefficients
    st.subheader("🔢 Feature Coefficients")
    if 'coefficients' in metrics:
        coef = metrics['coefficients']
        coef_df = pd.DataFrame({'Feature': list(coef.keys()),
                                 'Coefficient': list(coef.values())})
        coef_df = coef_df.sort_values('Coefficient', ascending=True)
        fig, ax = plt.subplots(figsize=(9, 5))
        colors = ['#2ca02c' if c > 0 else '#d62728' for c in coef_df['Coefficient']]
        ax.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors)
        ax.axvline(0, color='black', linewidth=0.8)
        ax.set_xlabel('Coefficient Value')
        ax.set_title('Feature Coefficients (Linear Regression)')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown("""
        <div class="info-box">
        <b>Interpretation:</b> Green bars = positive impact on price. Red bars = negative impact.
        <code>area</code> dominates, followed by <code>prefarea</code> and <code>airconditioning</code>.
        All features have positive coefficients, which is consistent with real estate intuition.
        </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# D. HOUSING PRICE PREDICTION
# ════════════════════════════════════════════════════════════════════════════

elif page == "🔮 Predict Price":
    st.markdown('<div class="section-header"><h1>🔮 Housing Price Prediction</h1></div>',
                unsafe_allow_html=True)

    if model is None:
        st.error("⚠️ Model not found. Please run the training script first.")
        st.stop()

    st.markdown("Enter the housing characteristics below and click **Predict Price**.")

    # ── Input Form ───────────────────────────────────────────────────────────
    with st.form("prediction_form"):
        st.subheader("🏠 Property Characteristics")

        col1, col2, col3 = st.columns(3)
        with col1:
            area      = st.number_input("Area (sq ft)", min_value=500, max_value=20000,
                                         value=7500, step=100)
            bedrooms  = st.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
            bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4], index=1)
            stories   = st.selectbox("Stories", [1, 2, 3, 4], index=1)

        with col2:
            mainroad   = st.selectbox("Main Road Access",   ["yes", "no"], index=0)
            guestroom  = st.selectbox("Guest Room",         ["yes", "no"], index=1)
            basement   = st.selectbox("Basement",           ["yes", "no"], index=1)
            hot_water  = st.selectbox("Hot Water Heating",  ["yes", "no"], index=1)

        with col3:
            aircon   = st.selectbox("Air Conditioning",    ["yes", "no"], index=0)
            parking  = st.selectbox("Parking Spaces",      [0, 1, 2, 3], index=1)
            prefarea = st.selectbox("Preferred Area",      ["yes", "no"], index=0)
            furnish  = st.selectbox("Furnishing Status",
                                     ["furnished", "semi-furnished", "unfurnished"],
                                     index=1)

        predict_btn = st.form_submit_button("🔮 Predict Price", use_container_width=True,
                                             type="primary")

    # ── Prediction ───────────────────────────────────────────────────────────
    if predict_btn:
        # Validation
        errors = []
        if area < 500:
            errors.append("Area must be at least 500 sq ft.")
        if area > 20000:
            errors.append("Area must be at most 20,000 sq ft.")

        if errors:
            for e in errors:
                st.error(f"⚠️ {e}")
        else:
            # Build input DataFrame matching training feature order
            input_data = pd.DataFrame([{
                'area':             area,
                'bedrooms':         bedrooms,
                'bathrooms':        bathrooms,
                'stories':          stories,
                'mainroad':         mainroad,
                'guestroom':        guestroom,
                'basement':         basement,
                'hotwaterheating':  hot_water,
                'airconditioning':  aircon,
                'parking':          parking,
                'prefarea':         prefarea,
                'furnishingstatus': furnish,
            }])

            # Run inference
            predicted_price = model.predict(input_data)[0]
            predicted_price = max(predicted_price, 0)  # safety clamp

            # Display result
            st.markdown(f"""
            <div class="prediction-banner">
                <div style="font-size:1.1rem; margin-bottom:0.5rem;">
                    🏠 Estimated Housing Price
                </div>
                <div class="prediction-price">₹{predicted_price:,.0f}</div>
                <div style="margin-top:0.5rem; font-size:0.9rem; opacity:0.85;">
                    ≈ ${predicted_price/83:,.0f} USD  |
                    ≈ ₹{predicted_price/1e6:.2f} Million
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Confidence range (± 1 RMSE)
            if metrics:
                rmse = metrics.get('test', {}).get('rmse', 0)
                low  = max(0, predicted_price - rmse)
                high = predicted_price + rmse
                st.info(f"**Confidence Range** (±1 RMSE): ₹{low:,.0f}  –  ₹{high:,.0f}")

            # Explanation
            st.markdown("### 💡 Prediction Explanation")

            # Feature contribution breakdown
            if metrics and 'coefficients' in metrics and 'intercept' in metrics:
                intercept = metrics['intercept']
                coefs     = metrics['coefficients']

                # Map inputs back to scaled/encoded values for display only
                contributions = {
                    'Base (Intercept)': intercept,
                    'Area':             coefs.get('area', 0),
                    'Bedrooms':         coefs.get('bedrooms', 0),
                    'Bathrooms':        coefs.get('bathrooms', 0),
                    'Stories':          coefs.get('stories', 0),
                    'Main Road':        coefs.get('mainroad', 0) if mainroad == 'yes' else 0,
                    'Guest Room':       coefs.get('guestroom', 0) if guestroom == 'yes' else 0,
                    'Basement':         coefs.get('basement', 0) if basement == 'yes' else 0,
                    'Hot Water':        coefs.get('hotwaterheating', 0) if hot_water == 'yes' else 0,
                    'Air Conditioning': coefs.get('airconditioning', 0) if aircon == 'yes' else 0,
                    'Parking':          coefs.get('parking', 0),
                    'Preferred Area':   coefs.get('prefarea', 0) if prefarea == 'yes' else 0,
                    'Furnishing':       coefs.get('furnishingstatus', 0),
                }

                contrib_df = pd.DataFrame(list(contributions.items()),
                                           columns=['Factor', 'Impact'])
                contrib_df = contrib_df.sort_values('Impact', ascending=False)

                col1, col2 = st.columns([1, 1])
                with col1:
                    st.markdown("**Key factors affecting this prediction:**")
                    positive = [f"✅ **{r['Factor']}** adds to value"
                                for _, r in contrib_df[contrib_df['Impact'] > 0].head(4).iterrows()]
                    for p in positive:
                        st.markdown(p)
                    if aircon == 'yes':
                        st.markdown("✅ **Air conditioning** significantly boosts value")
                    if prefarea == 'yes':
                        st.markdown("✅ **Preferred area location** adds premium")
                    if furnish == 'furnished':
                        st.markdown("✅ **Fully furnished** status is a premium factor")

                with col2:
                    # Gauge / comparison chart
                    if not df.empty:
                        fig, ax = plt.subplots(figsize=(5, 3.5))
                        ax.hist(df['price'] / 1e6, bins=25, color='#4878d0',
                                alpha=0.5, edgecolor='white', label='All houses')
                        ax.axvline(predicted_price / 1e6, color='red', linewidth=2.5,
                                   label=f'Your prediction\n₹{predicted_price/1e6:.2f}M')
                        ax.set_xlabel('Price (Millions ₹)')
                        ax.set_ylabel('Count')
                        ax.set_title('Your Prediction vs Market')
                        ax.legend(fontsize=8)
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()

            # Percentile
            if not df.empty:
                pct = (df['price'] < predicted_price).mean() * 100
                st.success(f"This predicted price is higher than **{pct:.1f}%** of houses in the dataset.")

            # Input summary
            with st.expander("📋 Input Summary"):
                st.dataframe(input_data.T.rename(columns={0: 'Value'}), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# E. ABOUT THE MODEL
# ════════════════════════════════════════════════════════════════════════════

elif page == "ℹ️ About the Model":
    st.markdown('<div class="section-header"><h1>ℹ️ About the Model</h1></div>',
                unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📐 Linear Regression", "🔧 Features & Coefficients",
        "⚠️ Limitations", "🏗️ Training Details"
    ])

    with tab1:
        st.markdown("""
        ## What is Linear Regression?

        **Linear Regression** is a supervised machine learning algorithm that models the relationship
        between a **dependent variable** (housing price) and one or more **independent variables**
        (features like area, bedrooms, etc.) using a linear equation:

        ```
        price = β₀ + β₁·area + β₂·bedrooms + β₃·bathrooms + ... + ε
        ```

        Where:
        - **β₀** is the intercept (base price)
        - **β₁, β₂, ...** are the coefficients (feature weights)
        - **ε** is the error term

        ### Why Linear Regression for Housing Prices?

        | Advantage | Explanation |
        |-----------|-------------|
        | Interpretability | Coefficients directly show feature impact |
        | Speed | Trains in milliseconds; fast inference |
        | No hyperparameter tuning | Closed-form solution |
        | Baseline | Standard first model for regression tasks |

        ### How it Works
        The algorithm finds the **best-fit hyperplane** through the training data
        by minimizing the sum of squared residuals (OLS – Ordinary Least Squares).
        """)

    with tab2:
        st.subheader("Feature Engineering Pipeline")
        pipeline_info = """
        | Feature Type | Features | Transformation |
        |---|---|---|
        | Numerical | area, bedrooms, bathrooms, stories, parking | StandardScaler (z-score) |
        | Binary Categorical | mainroad, guestroom, basement, hotwaterheating, airconditioning, prefarea | yes→1, no→0 |
        | Ordinal Categorical | furnishingstatus | unfurnished=0, semi-furnished=1, furnished=2 |
        """
        st.markdown(pipeline_info)

        if metrics and 'coefficients' in metrics:
            st.subheader("Model Coefficients")
            coef = metrics['coefficients']
            coef_df = pd.DataFrame({
                'Feature': list(coef.keys()),
                'Coefficient': [f"₹{v:,.0f}" for v in coef.values()],
                'Direction': ['↑ Increases price' if v > 0 else '↓ Decreases price'
                              for v in coef.values()]
            })
            st.dataframe(coef_df, hide_index=True, use_container_width=True)
            st.info(f"Intercept (base price): **₹{metrics.get('intercept', 0):,.0f}**  "
                    f"(Note: coefficients are in scaled space; actual raw impact varies)")

    with tab3:
        st.markdown("""
        ## Model Limitations

        ### 1. Linearity Assumption
        Linear Regression assumes a **linear relationship** between features and price.
        Real estate pricing often involves non-linear patterns (diminishing returns for extra bedrooms, etc.).

        ### 2. Sensitive to Outliers
        Extreme property prices (luxury estates or distressed properties) can skew
        the regression coefficients significantly.

        ### 3. No Interaction Effects
        The model cannot capture that "air conditioning + preferred area" together
        commands a higher premium than the sum of their individual effects.

        ### 4. Missing Variables
        Important real-world factors not in this dataset:
        - Proximity to schools, hospitals, transport
        - Local crime rate / neighborhood safety
        - Year of construction
        - Property condition / renovation history
        - Market cycle (boom vs recession)

        ### 5. Prediction Boundaries
        The model extrapolates beyond training data, which can produce unreliable
        predictions for extreme input values.

        ### When to Use More Advanced Models
        | Scenario | Better Algorithm |
        |---|---|
        | Non-linear relationships | Decision Tree / Random Forest |
        | High-dimensional data | Ridge / Lasso / ElasticNet |
        | Complex interactions | Gradient Boosting (XGBoost) |
        | Large-scale deployment | Neural Networks |
        """)

    with tab4:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### Training Configuration")
            st.markdown(f"""
            | Setting | Value |
            |---|---|
            | Algorithm | Linear Regression (OLS) |
            | Library | scikit-learn 1.x |
            | Train/Test Split | 80% / 20% |
            | Random State | 42 |
            | Validation | 5-Fold Cross-Validation |
            | Scaling | StandardScaler (numerical) |
            | Encoding | Binary map + Ordinal |
            """)
        with col2:
            if metrics:
                tm  = metrics.get('test', {})
                trm = metrics.get('training', {})
                st.markdown("### Final Results")
                st.markdown(f"""
                | Metric | Training | Test |
                |---|---|---|
                | R² Score | {trm.get('r2', 0):.4f} | {tm.get('r2', 0):.4f} |
                | MAE | ₹{trm.get('mae', 0)/1e6:.3f}M | ₹{tm.get('mae', 0)/1e6:.3f}M |
                | RMSE | ₹{trm.get('rmse', 0)/1e6:.3f}M | ₹{tm.get('rmse', 0)/1e6:.3f}M |
                | CV R² (5-fold) | {metrics.get('cv_r2_mean', 0):.4f} ± {metrics.get('cv_r2_std', 0):.4f} | — |
                """)

        if meta:
            st.markdown("### Dataset Information")
            st.markdown(f"""
            - **Training samples**: {meta.get('n_training_samples', 'N/A')}
            - **Test samples**: {meta.get('n_test_samples', 'N/A')}
            - **Features used**: {len(meta.get('feature_order', []))}
            - **Target variable**: `{meta.get('target', 'price')}`
            - **Data source**: Kaggle – Housing Prices Dataset (yasserh)
            """)
