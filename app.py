import pickle
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import MinMaxScaler

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="HomeValue | California Price Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CUSTOM CSS - PROFESSIONAL UI
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --green: #176B50;
    --dark-green: #104D39;
    --light-green: #EAF4EF;
    --text: #17231F;
    --muted: #718078;
    --border: #E5ECE7;
    --background: #F5F8F6;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: var(--background);
    color: var(--text);
}

[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--text);
    letter-spacing: -0.5px;
}

/* BRAND */

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 20px;
}

.brand-icon {
    background: var(--green);
    color: white;
    width: 45px;
    height: 45px;
    border-radius: 13px;
    display: flex;
    justify-content: center;
    align-items: center;
    font-size: 24px;
}

.brand-name {
    font-family: 'Manrope', sans-serif;
    font-size: 19px;
    font-weight: 800;
    color: var(--text);
}

.brand-sub {
    color: var(--muted);
    font-size: 10px;
    letter-spacing: 1px;
}

/* HERO SECTION */

.hero {
    background: linear-gradient(115deg, #104D39, #176B50, #328365);
    padding: 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 10px 30px rgba(23,107,80,0.12);
}

.hero-label {
    color: #C7E5D6;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero-title {
    color: white !important;
    font-family: 'Manrope', sans-serif;
    font-size: 35px;
    font-weight: 800;
    line-height: 1.2;
    margin-top: 12px;
    margin-bottom: 12px;
}

.hero-description {
    color: #E1EFE7;
    font-size: 14px;
    line-height: 1.7;
    max-width: 650px;
}

/* SECTION HEADINGS */

.section-label {
    color: var(--green);
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 7px;
}

.section-title {
    font-family: 'Manrope', sans-serif;
    font-size: 22px;
    font-weight: 800;
    color: var(--text);
    margin-bottom: 5px;
}

.section-description {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 18px;
}

/* PRICE CARD */

.price-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 28px;
    min-height: 185px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.03);
}

.price-label {
    color: var(--muted);
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.price-value {
    color: var(--green);
    font-family: 'Manrope', sans-serif;
    font-size: 38px;
    font-weight: 800;
    margin-top: 14px;
    margin-bottom: 12px;
    overflow-wrap: anywhere;
}

.price-description {
    color: var(--muted);
    font-size: 11px;
    line-height: 1.6;
}

/* INFORMATION CARDS */

.info-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px;
    min-height: 115px;
    margin-bottom: 12px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.025);
}

.info-label {
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
}

.info-value {
    color: var(--green);
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 800;
    margin-top: 8px;
}

.info-description {
    color: var(--muted);
    font-size: 10px;
    margin-top: 4px;
}

/* BUTTON */

div[data-testid="stButton"] button,
div[data-testid="stFormSubmitButton"] button {
    background: var(--green);
    color: white;
    border: none;
    border-radius: 11px;
    min-height: 45px;
    font-weight: 700;
    transition: 0.2s;
}

div[data-testid="stButton"] button:hover,
div[data-testid="stFormSubmitButton"] button:hover {
    background: var(--dark-green);
    color: white;
    border: none;
}

/* EXPANDER */

[data-testid="stExpander"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 13px;
}

/* FOOTER */

.footer {
    text-align: center;
    color: var(--muted);
    font-size: 11px;
    border-top: 1px solid var(--border);
    padding-top: 22px;
    margin-top: 35px;
}

.feature-tag {
    display: inline-block;
    background: var(--light-green);
    color: var(--dark-green);
    border: 1px solid #D8E9DF;
    padding: 7px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    margin: 4px;
}

@media(max-width: 700px) {
    .block-container {
        padding: 1rem;
    }

    .hero {
        padding: 24px;
    }

    .hero-title {
        font-size: 27px;
    }

    .price-value {
        font-size: 29px;
    }
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD CALIFORNIA HOUSING DATASET
# ==================================================

@st.cache_data
def load_dataset():

    data = fetch_california_housing()

    df = pd.DataFrame(
        data.data,
        columns=data.feature_names
    )

    df["MedHouseVal"] = data.target

    return df


@st.cache_resource
def load_scaler():

    df = load_dataset()

    feature_columns = [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude"
    ]

    scaler = MinMaxScaler()

    scaler.fit(df[feature_columns])

    return scaler


# ==================================================
# 4. LOAD TRAINED ML MODEL
# ==================================================

@st.cache_resource
def load_model():

    model_path = Path(__file__).resolve().parent / "chatgpt_for_house.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            "chatgpt_for_house.pkl was not found. "
            "Keep the model file in the same folder as app.py."
        )

    with model_path.open("rb") as file:

        model = pickle.load(file)

    return model


try:

    model = load_model()
    scaler = load_scaler()

except Exception as error:

    st.error(f"Unable to load prediction resources: {error}")

    st.info(
        "Please check your model file and requirements.txt."
    )

    st.stop()


# ==================================================
# 5. FEATURE CONFIGURATION
# ==================================================

feature_columns = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude"
]

feature_config = {

    "MedInc": {
        "label": "Median Income",
        "min": 0.49,
        "max": 15.01,
        "default": 4.00,
        "step": 0.01,
        "format": "%.2f"
    },

    "HouseAge": {
        "label": "House Age",
        "min": 1.0,
        "max": 52.0,
        "default": 30.0,
        "step": 1.0,
        "format": "%.0f"
    },

    "AveRooms": {
        "label": "Average Rooms",
        "min": 0.84,
        "max": 141.91,
        "default": 5.50,
        "step": 0.1,
        "format": "%.1f"
    },

    "AveBedrms": {
        "label": "Average Bedrooms",
        "min": 0.33,
        "max": 34.07,
        "default": 1.10,
        "step": 0.1,
        "format": "%.1f"
    },

    "Population": {
        "label": "Population",
        "min": 3.0,
        "max": 35682.0,
        "default": 1200.0,
        "step": 1.0,
        "format": "%.0f"
    },

    "AveOccup": {
        "label": "Average Occupancy",
        "min": 0.69,
        "max": 1243.34,
        "default": 3.0,
        "step": 0.1,
        "format": "%.1f"
    },

    "Latitude": {
        "label": "Latitude",
        "min": 32.54,
        "max": 41.95,
        "default": 37.50,
        "step": 0.01,
        "format": "%.2f"
    }
}


# ==================================================
# 6. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("""
    <div class="brand">

        <div class="brand-icon">⌂</div>

        <div>
            <div class="brand-name">HomeValue</div>
            <div class="brand-sub">PROPERTY PRICE PREDICTOR</div>
        </div>

    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### 🏡 Property Details")

    st.caption(
        "Adjust the following features to estimate a house price."
    )

    # INPUT FORM

    with st.form("house_prediction_form"):

        all_values = {}

        for feature in feature_columns:

            config = feature_config[feature]

            all_values[feature] = st.slider(
                config["label"],
                min_value=config["min"],
                max_value=config["max"],
                value=config["default"],
                step=config["step"],
                format=config["format"],
                key=f"slider_{feature}"
            )

        predict_button = st.form_submit_button(
            "✦  Predict House Price",
            use_container_width=True
        )

    st.divider()

    st.markdown("### ⚙️ Model Information")

    st.caption("Algorithm: Linear Regression")

    st.caption("Dataset: California Housing")

    st.caption("Preprocessing: MinMaxScaler")

    st.caption("Currency: USD")


# ==================================================
# 7. PREDICTION LOGIC
# ==================================================

if "prediction" not in st.session_state:

    st.session_state.prediction = None

    st.session_state.input_values = None


if predict_button:

    input_data = pd.DataFrame(
        [[all_values[column] for column in feature_columns]],
        columns=feature_columns
    )

    scaled_input = scaler.transform(input_data)

    prediction = model.predict(scaled_input)[0]

    # Preserve original project's USD conversion

    predicted_price = float(prediction) * 100000

    st.session_state.prediction = predicted_price

    st.session_state.input_values = all_values.copy()


# ==================================================
# 8. MAIN HERO SECTION
# ==================================================

st.markdown("""
<div class="hero">

    <div class="hero-label">
        SMART REAL ESTATE ANALYTICS
    </div>

    <div class="hero-title">
        Discover Your Home's<br>
        Estimated Market Value.
    </div>

    <div class="hero-description">
        An intelligent house price prediction application
        powered by Machine Learning. Explore property
        values using important housing and location features.
    </div>

</div>
""", unsafe_allow_html=True)


# ==================================================
# 9. PREDICTION RESULT
# ==================================================

left_col, right_col = st.columns(
    [1.35, 1],
    gap="large"
)


with left_col:

    st.markdown("""
    <div class="section-label">
        PROPERTY VALUATION
    </div>

    <div class="section-title">
        Estimated House Price
    </div>

    <div class="section-description">
        Your machine learning prediction result.
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.prediction is not None:

        st.markdown(f"""
        <div class="price-card">

            <div class="price-label">
                ESTIMATED PROPERTY VALUE · USD
            </div>

            <div class="price-value">
                ${st.session_state.prediction:,.2f}
            </div>

            <div class="price-description">
                Prediction generated successfully using
                your selected property features.
                <br>
                This is an educational model estimate,
                not a professional property appraisal.
            </div>

        </div>
        """, unsafe_allow_html=True)

        st.success("House price prediction completed successfully!")

    else:

        st.markdown("""
        <div class="price-card">

            <div class="price-label">
                ESTIMATED PROPERTY VALUE
            </div>

            <div class="price-value">
                Ready to Predict
            </div>

            <div class="price-description">
                Select your property details from the sidebar
                and click Predict House Price to see your result.
            </div>

        </div>
        """, unsafe_allow_html=True)


with right_col:

    st.markdown("""
    <div class="section-label">
        PROJECT OVERVIEW
    </div>

    <div class="section-title">
        Model Information
    </div>

    <div class="section-description">
        An overview of the prediction system.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="info-card">

            <div class="info-label">
                ML Algorithm
            </div>

            <div class="info-value" style="font-size:19px;">
                Linear Regression
            </div>

            <div class="info-description">
                Supervised Learning
            </div>

        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">

            <div class="info-label">
                Input Features
            </div>

            <div class="info-value">
                07
            </div>

            <div class="info-description">
                Housing Features
            </div>

        </div>
        """, unsafe_allow_html=True)


# ==================================================
# 10. PROPERTY DETAILS
# ==================================================

st.markdown("<br>", unsafe_allow_html=True)

st.markdown("""
<div class="section-label">
    PROPERTY ANALYTICS
</div>

<div class="section-title">
    Selected Property Details
</div>

<div class="section-description">
    Overview of the housing features used for prediction.
</div>
""", unsafe_allow_html=True)


if st.session_state.input_values is not None:

    displayed_values = st.session_state.input_values

else:

    displayed_values = {
        feature: config["default"]
        for feature, config in feature_config.items()
    }


property_details = [

    (
        "Median Income",
        f"{displayed_values['MedInc']:.2f}",
        "Income index"
    ),

    (
        "House Age",
        f"{displayed_values['HouseAge']:.0f} Years",
        "Median house age"
    ),

    (
        "Average Rooms",
        f"{displayed_values['AveRooms']:.1f}",
        "Rooms per household"
    ),

    (
        "Average Bedrooms",
        f"{displayed_values['AveBedrms']:.1f}",
        "Bedrooms per household"
    ),

    (
        "Population",
        f"{displayed_values['Population']:,.0f}",
        "District population"
    ),

    (
        "Average Occupancy",
        f"{displayed_values['AveOccup']:.1f}",
        "People per household"
    ),

    (
        "Latitude",
        f"{displayed_values['Latitude']:.2f}°",
        "California location"
    )

]


detail_columns = st.columns(4)

for index, (label, value, description) in enumerate(property_details):

    with detail_columns[index % 4]:

        st.markdown(f"""
        <div class="info-card">

            <div class="info-label">
                {label}
            </div>

            <div class="info-value">
                {value}
            </div>

            <div class="info-description">
                {description}
            </div>

        </div>
        """, unsafe_allow_html=True)


# ==================================================
# 11. ABOUT THE PROJECT
# ==================================================

st.markdown("<br>", unsafe_allow_html=True)

with st.expander("📌 About This Project & Technologies"):

    about_col, tech_col = st.columns(2, gap="large")

    with about_col:

        st.markdown("### About the Project")

        st.write("""
        California House Price Prediction is a Machine Learning
        application that estimates house prices based on different
        housing and geographical features.

        Users can adjust property information and receive an
        estimated house value through a trained prediction model.
        """)

        st.markdown("### Key Features")

        st.markdown("""
        - Interactive property input sliders.
        - Machine Learning based price prediction.
        - Seven housing-related input features.
        - Instant estimated house price.
        - Clean and responsive interface.
        """)

    with tech_col:

        st.markdown("### Technologies Used")

        st.markdown("""
        <span class="feature-tag">Python</span>
        <span class="feature-tag">Streamlit</span>
        <span class="feature-tag">Pandas</span>
        <span class="feature-tag">NumPy</span>
        <span class="feature-tag">Scikit-learn</span>
        <span class="feature-tag">Pickle</span>
        """, unsafe_allow_html=True)

        st.markdown("### Machine Learning")

        st.write("""
        **Algorithm:** Linear Regression

        **Preprocessing:** MinMaxScaler

        **Dataset:** California Housing Dataset

        **Model File:** chatgpt_for_house.pkl
        """)


# ==================================================
# 12. FOOTER
# ==================================================

st.markdown("""
<div class="footer">

    Built with Python & Streamlit

    <br><br>

    <strong style="color:#176B50;">
        SufiNex
    </strong>

    | California House Price Prediction Project

</div>
""", unsafe_allow_html=True)
