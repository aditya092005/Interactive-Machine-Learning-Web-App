# Interactive-Machine-Learning-Web-App

import streamlit as st
import pandas as pd
import joblib

# Load saved model
data = joblib.load("model/breast_cancer_model.pkl")

model = data["model"]
features = data["features"]

# Page configuration
st.set_page_config(page_title="Cancer Prediction App", page_icon="🏥")

st.title("🏥 Breast Cancer Prediction System")
st.write("Enter the required values to predict whether a tumor is Benign or Malignant.")

st.divider()

# Input sliders
st.subheader("Enter Medical Features")

input_values = {}

col1, col2 = st.columns(2)

for i, feature in enumerate(features):
    with (col1 if i % 2 == 0 else col2):
        minimum = float(data["minimum"][feature])
        maximum = float(data["maximum"][feature])
        default = float(data["median"][feature])

        input_values[feature] = st.slider(
            feature.replace("_", " ").title(),
            min_value=minimum,
            max_value=maximum,
            value=default,
            step=(maximum - minimum) / 1000
        )

# Prediction button
if st.button("Predict Tumor Type", type="primary"):

    input_df = pd.DataFrame([input_values])

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    result = data["target_names"][prediction]

    st.divider()
    st.subheader("Prediction Result")

    if result == "benign":
        st.success("Prediction: Benign Tumor")
    else:
        st.error("Prediction: Malignant Tumor")

    st.write("Prediction Confidence:", round(max(probabilities) * 100, 2), "%")

    st.write("### Prediction Probabilities")
    probability_df = pd.DataFrame({
        "Tumor Type": data["target_names"],
        "Probability (%)": probabilities * 100
    })

    st.dataframe(probability_df, hide_index=True)

st.divider()

st.caption("Machine Learning Project | Built using Python, Scikit-Learn and Streamlit")
st.warning("Educational project only. This model is not a medical diagnostic tool.")

