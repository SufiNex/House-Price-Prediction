import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import MinMaxScaler

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏡",
    layout="wide"
)

# ---------------- SIMPLE DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: #F7F9F8;
}

[data-testid="stSidebar"] {
    background: white;
}

h1, h2, h3 {
    color: #183B30;
}

.price-card {
    background: white;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #E2EAE5;
}

.price {
    color: #176B50;
    font-size: 36px;
    font-weight: 800;
}

.stButton button, 
.stFormSubmitButton button {
    background: #176B50;
    color: white;
    border-radius: 8px;
    border: none;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATASET ----------------

@st.cache_data
def load_data():
    data = fetch_california_housing()
    return pd.DataFrame(
        data.data,
        columns=data.feature_names
    )


@st.cache_resource
def load_scaler():
    df = load_data()
    features = [
        "MedInc", "HouseAge", "AveRooms",
        "AveBedrms", "Population", "AveOccup", "Latitude"
    ]
    scaler = MinMaxScaler()
    scaler.fit(df[features])
    return scaler


@st.cache_resource
def load_model():
    path = Path(__file__).parent / "chatgpt_for_house.pkl"
    with open(path, "rb") as file:
        return pickle.load(file)


try:
    model = load_model()
    scaler = load_scaler()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# ---------------- FEATURES ----------------

features = [
    "MedInc", "HouseAge", "AveRooms",
    "AveBedrms", "Population", "AveOccup", "Latitude"
]

settings = {
    "MedInc": (0.49, 15.01, 4.0, 0.1),
    "HouseAge": (1, 52, 30, 1),
    "AveRooms": (0.84, 141.91, 5.5, 0.1),
    "AveBedrms": (0.33, 34.07, 1.1, 0.1),
    "Population": (3, 35682, 1200, 1),
    "AveOccup": (0.69, 1243.34, 3.0, 0.1),
    "Latitude": (32.54, 41.95, 37.5, 0.1)
}

# ---------------- SIDEBAR ----------------

st.sidebar.title("🏡 Property Details")
st.sidebar.caption("Enter housing information")

with st.sidebar.form("prediction_form"):

    values = {}

    for feature in features:
        minimum, maximum, default, step = settings[feature]

        values[feature] = st.slider(
            feature,
            minimum,
            maximum,
            default,
            step=step
        )

    submitted = st.form_submit_button(
        "Predict House Price",
        use_container_width=True
    )

# ---------------- HEADER ----------------

st.title("🏡 California House Price Prediction")

st.caption(
    "Machine Learning Based Property Price Estimation"
)

st.divider()

st.subheader("Welcome to HomeValue")

st.write(
    "Estimate California house prices using housing features "
    "and a Machine Learning prediction model."
)

# ---------------- PREDICTION ----------------

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if submitted:

    input_data = pd.DataFrame(
        [[values[f] for f in features]],
        columns=features
    )

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)[0]

    st.session_state.prediction = float(prediction) * 100000

# ---------------- RESULT ----------------

st.subheader("💰 House Price Prediction")

if st.session_state.prediction is not None:

    st.markdown(
        f"""
        <div class="price-card">
            <p style="color:#718078;">Estimated House Price</p>
            <div class="price">
                ${st.session_state.prediction:,.2f}
            </div>
            <p style="color:#718078;">
                Your prediction has been generated successfully.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

else:
    st.info("Select property details and click Predict House Price.")

# ---------------- PROJECT INFORMATION ----------------

st.divider()

st.subheader("📌 About This Project")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Project Overview**")
    st.write(
        "This application predicts estimated California house "
        "prices using seven housing-related features."
    )

with col2:
    st.markdown("**Technologies Used**")
    st.write(
        "Python · Pandas · NumPy · Scikit-learn · Streamlit · Pickle"
    )

st.divider()

st.caption("Developed by SufiNex | California House Price Prediction")
