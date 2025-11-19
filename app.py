# ----------------------------
# ----------------------------
# Streamlit UI not fully functional yet.
# STILL UNDER DEVELOPMENT STATE
# ----------------------------
# ----------------------------


import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


MODEL_PATH = "chicago_house_price_rf_model.pkl"
CSV_PATH = "realest.csv"

@st.cache_resource
def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        return None, "Model file not found"
    try:
        with open(path, "rb") as f:
            mdl = pickle.load(f)
        return mdl, None
    except Exception as e:
        return None, str(e)


@st.cache_data
def load_reference_data(path=CSV_PATH):
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            try:
                return pd.read_excel(path)
            except Exception:
                return None
    return None

# ----------------------------
# ----------------------------
# Streamlit UI not fully functional yet.
# STILL UNDER DEVELOPMENT STATE
# ----------------------------
# ----------------------------

# ----------------------------
# Features
# ----------------------------
FEATURE_COLUMNS = ["Bedroom", "Space", "Room", "Lot", "Tax", "Bathroom", "Garage", "Condition"]
NUMERIC_COLS = ["Bedroom", "Space", "Room", "Lot", "Tax", "Bathroom"]
CAT_COLS = ["Garage", "Condition"]


@st.cache_resource
def build_safe_preprocessor():

    cat_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    num_enc = StandardScaler()

    dummy = pd.DataFrame({
        "Bedroom": [3],
        "Space": [2000],
        "Room": [6],
        "Lot": [4000],
        "Tax": [3000],
        "Bathroom": [2],
        "Garage": ["Yes"],
        "Condition": ["Good"]
    })

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_enc, NUMERIC_COLS),
            ("cat", cat_enc, CAT_COLS)
        ]
    )

    preprocessor.fit(dummy)
    return preprocessor

# ----------------------------
# ----------------------------
# Streamlit UI not fully functional yet.
# STILL UNDER DEVELOPMENT STATE
# ----------------------------
# ----------------------------

model, model_err = load_model()
ref_df = load_reference_data()
preprocessor = build_safe_preprocessor()


st.title("🏠 Chicago House Price Predictor")
st.write("A Streamlit app aligned with your trained model and dataset.")

# if model is None:
#     st.warning(f"Model not loaded: {model_err}")
# else:
#     st.success(f"Loaded model: {type(model).__name__}")

st.header("Input property details")
col1, col2 = st.columns(2)
with col1:
    Bedroom = st.number_input("Bedroom", 0, 10, 3)
    Space = st.number_input("Space (sqft)", 100.0, 20000.0, 2000.0)
    Room = st.number_input("Rooms (total)", 1, 20, 6)
with col2:
    Lot = st.number_input("Lot (sqft)", 100.0, 200000.0, 4000.0)
    Tax = st.number_input("Tax", 0.0, 1000000.0, 3000.0)
    Bathroom = st.number_input("Bathrooms", 0.0, 10.0, 2.0)

Garage = st.selectbox("Garage", ["Yes", "No"])
Condition = st.selectbox("Condition", ["Good", "Fair", "Excellent"])

# ----------------------------
# ----------------------------
# Streamlit UI not fully functional yet.
# STILL UNDER DEVELOPMENT STATE
# ----------------------------
# ----------------------------

input_data = pd.DataFrame({
    "Bedroom": [Bedroom],
    "Space": [Space],
    "Room": [Room],
    "Lot": [Lot],
    "Tax": [Tax],
    "Bathroom": [Bathroom],
    "Garage": [Garage],
    "Condition": [Condition]
})

if st.button("🔍 Predict Price"):
    try:
        # Predict directly without re-fitting preprocessor mismatch
        X_processed = preprocessor.transform(input_data)

        # Adjust in case model expects fewer features
        if X_processed.shape[1] != model.n_features_in_:
            X_processed = X_processed[:, :model.n_features_in_]

        prediction = model.predict(X_processed)
        st.success(f"Estimated Price: ${float(prediction[0]):,.2f}")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

with st.expander("📊 Reference data (first rows)"):
    if ref_df is not None:
        st.dataframe(ref_df.head())
    else:
        st.write("No reference dataset found.")

# ----------------------------
# ----------------------------
# Streamlit UI not fully functional yet.
# STILL UNDER DEVELOPMENT STATE
# ----------------------------
# ----------------------------