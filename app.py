import streamlit as st
import numpy as np
import joblib

# Load the trained model
model = joblib.load("logistic_model.pkl")

st.set_page_config(page_title="Heart Disease Predictor", layout="centered")
st.title("💓 Heart Disease Prediction App")
st.write("This app uses logistic regression to predict the risk of heart disease based on selected patient features.")

# Input form
with st.form("prediction_form"):
    st.subheader("📝 Enter Patient Information")

    # sex
    sex = st.selectbox("Sex", ["Male", "Female"])
    sex = 1 if sex == "Male" else 0

    # chest pain type
    cp = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"])
    chest_pain_type = ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"].index(cp)

    # rest_ecg
    rest_ecg = st.selectbox("Rest ECG", ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
    rest_ecg = ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"].index(rest_ecg)

    # exercise_induced_angina
    ex_angina = st.selectbox("Exercise-Induced Angina", ["No", "Yes"])
    ex_angina = 0 if ex_angina == "No" else 1

    # oldpeak
    oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 6.0, 1.0, step=0.1)

    # slope
    slope = st.selectbox("Slope of the Peak Exercise ST Segment", ["Upsloping", "Flat", "Downsloping"])
    slope = ["Upsloping", "Flat", "Downsloping"].index(slope)

    # vessels
    vessels = st.selectbox("Number of Vessels Colored by Fluoroscopy", ["0", "1", "2", "3"])
    vessels = int(vessels)

    # thalassemia
    thal = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversible Defect"])
    thalassemia = ["Normal", "Fixed Defect", "Reversible Defect"].index(thal) + 1  # since your map starts from 1

    submitted = st.form_submit_button("Predict")

# Prediction logic
if submitted:
    input_data = np.array([[sex, chest_pain_type, rest_ecg, ex_angina, oldpeak, slope, vessels, thalassemia]])
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]  # Probability of class 1 (disease)

    st.write(f" **Model Confidence**: {probability:.2%} chance of Heart Disease")

    if prediction == 1:
        st.error("🔴 **High risk of heart disease. Please consult a doctor.**")
    else:
        st.success("🟢 **Low risk of heart disease. Stay healthy!**")
