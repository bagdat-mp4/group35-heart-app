import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️")


# Load the saved Pipeline once (it is NOT retrained in the app)
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()

st.title("Heart Disease Predictor")
st.write(
    "Enter a patient's clinical data to predict whether heart disease is likely. "
    "The model is a Logistic Regression trained on the UCI Cleveland Heart Disease dataset (303 patients)."
)
st.caption("Group 35 · Introduction to Machine Learning · Study project, not medical advice.")

# Text labels shown to the user -> numeric codes used by the model
CP = {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic (no chest pain)"}
RESTECG = {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"}
SLOPE = {1: "Upsloping", 2: "Flat", 3: "Downsloping"}
THAL = {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}
YES_NO = {0: "No", 1: "Yes"}

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age (years)", min_value=20, max_value=90, value=55)
    sex = st.selectbox("Sex", [0, 1], format_func=lambda v: "Female" if v == 0 else "Male", index=1)
    cp = st.selectbox("Chest pain type", list(CP), format_func=CP.get, index=3)
    trestbps = st.number_input("Resting blood pressure (mm Hg)", min_value=80, max_value=220, value=130)
    chol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=240)
    fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", list(YES_NO), format_func=YES_NO.get)
    restecg = st.selectbox("Resting ECG", list(RESTECG), format_func=RESTECG.get)
with col2:
    thalach = st.number_input("Maximum heart rate (bpm)", min_value=60, max_value=220, value=150)
    exang = st.selectbox("Exercise-induced angina", list(YES_NO), format_func=YES_NO.get)
    oldpeak = st.number_input("ST depression (oldpeak)", min_value=0.0, max_value=7.0, value=1.0, step=0.1)
    slope = st.selectbox("Slope of peak exercise ST", list(SLOPE), format_func=SLOPE.get, index=1)
    ca = st.selectbox("Major vessels coloured (ca)", [0, 1, 2, 3])
    thal = st.selectbox("Thallium test (thal)", list(THAL), format_func=THAL.get)

if st.button("Predict", type="primary"):
    # One row with the same column names as the training data (raw values;
    # the Pipeline does the imputing, log1p, one-hot encoding and scaling)
    X = pd.DataFrame([{
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
    }])
    prob = model.predict_proba(X)[0, 1]     # probability of class 1 (disease)
    pred = model.predict(X)[0]              # 1 if prob >= 0.5

    if pred == 1:
        st.error(f"Prediction: Heart disease likely (probability {prob:.1%})")
    else:
        st.success(f"Prediction: No heart disease (probability of disease {prob:.1%})")
    st.progress(float(prob))
