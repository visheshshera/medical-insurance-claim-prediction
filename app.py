import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Insurance Claim Predictor", layout="centered")

BASE = Path(__file__).parent


@st.cache_resource
def load_model():
    return joblib.load(BASE / "models" / "best_model.pkl")


try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "Model file not found in the models/ folder. Run the notebook first to generate it."
    )
    st.stop()


@st.cache_resource
def get_category_options():
    fitted_pipeline = model.regressor_
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    encoder = preprocessor.named_transformers_["cat_transformer"].named_steps["encode"]

    columns = ["gender", "diabetic", "smoker", "region"]

    if len(columns) != len(encoder.categories_):
        raise ValueError("Column count does not match encoder categories.")

    return {col: list(cats) for col, cats in zip(columns, encoder.categories_)}


categories = get_category_options()

gender_options = categories["gender"]
diabetic_options = categories["diabetic"]
smoker_options = categories["smoker"]
region_options = categories["region"]

st.title("Health Insurance Claim Predictor")
st.write("Enter the details below to estimate the insurance claim amount.")

with st.form("input_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=60, value=30)
        bmi = st.number_input(
            "BMI", min_value=16.0, max_value=53.0, value=25.0, step=0.1
        )
        children = st.number_input(
            "Number of Children", min_value=0, max_value=5, value=0
        )
        region = st.selectbox("Region", options=region_options)

    with col2:
        bloodpressure = st.number_input(
            "Blood Pressure", min_value=80, max_value=140, value=120
        )
        gender = st.selectbox("Gender", options=gender_options)
        diabetic = st.selectbox("Diabetic", options=diabetic_options)
        smoker = st.selectbox("Smoker", options=smoker_options)

    submitted = st.form_submit_button("Predict Claim Amount")


def predict(input_data: pd.DataFrame) -> float:
    # The saved pipeline does preprocessing, prediction and the inverse log transform
    return float(model.predict(input_data)[0])


if submitted:
    input_data = pd.DataFrame(
        {
            "age": [age],
            "gender": [gender],
            "bmi": [bmi],
            "bloodpressure": [bloodpressure],
            "diabetic": [diabetic],
            "children": [children],
            "smoker": [smoker],
            "region": [region],
        }
    )

    result = predict(input_data)

    st.success(f"Estimated Claim Amount: ₹{result:,.2f}")