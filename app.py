import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️", layout="centered")


# 1. Load the saved Pipeline once (it is NOT retrained in the app)
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()

# 2. Text labels shown to the user -> numeric codes used by the model
CP = {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic (no chest pain)"}
RESTECG = {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"}
SLOPE = {1: "Upsloping", 2: "Flat", 3: "Downsloping"}
THAL = {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}
YES_NO = {0: "No", 1: "Yes"}
SEX = {0: "Female", 1: "Male"}

# 3. Default values and two real test-set patients for the demo
DEFAULT = dict(age=55, sex=1, cp=4, trestbps=130, chol=240, fbs=0, restecg=0,
               thalach=150, exang=0, oldpeak=1.0, slope=2, ca=0, thal=3)
HEALTHY = dict(age=34, sex=1, cp=1, trestbps=118, chol=182, fbs=0, restecg=2,
               thalach=174, exang=0, oldpeak=0.0, slope=1, ca=0, thal=3)
SICK = dict(age=46, sex=1, cp=4, trestbps=140, chol=311, fbs=0, restecg=0,
            thalach=120, exang=1, oldpeak=1.8, slope=2, ca=2, thal=7)

# Every input widget has a key = feature name, so a button can fill all of them
for name, value in DEFAULT.items():
    st.session_state.setdefault(name, value)


def fill(example):
    for name, value in example.items():
        st.session_state[name] = value


# 4. Sidebar: short facts about the model (for the demo)
with st.sidebar:
    st.header("About the model")
    st.markdown(
        "- **Data:** UCI Cleveland Heart Disease, 303 patients, 13 features\n"
        "- **Target:** heart disease (num > 0) vs no disease\n"
        "- **Model:** Logistic Regression in a scikit-learn Pipeline "
        "(imputing, log1p, one-hot encoding, scaling)\n"
        "- **Cross-validation accuracy:** 0.855\n"
        "- **Test recall:** 0.875 (found 28 of 32 sick patients)\n"
        "- **Threshold:** probability ≥ 50% → disease"
    )
    st.caption("Group 35 · Introduction to Machine Learning")

# 5. Title and description
st.title("❤️ Heart Disease Predictor")
st.write(
    "Enter a patient's clinical data and press **Predict** to see whether heart disease is likely. "
    "The model is a Logistic Regression trained on the UCI Cleveland Heart Disease dataset (303 patients)."
)

# 6. Buttons that fill the form with a real example patient
st.write("**Try an example patient:**")
b1, b2, b3 = st.columns(3)
b1.button("🟢 Healthy example", on_click=fill, args=(HEALTHY,), use_container_width=True)
b2.button("🔴 Sick example", on_click=fill, args=(SICK,), use_container_width=True)
b3.button("↺ Reset", on_click=fill, args=(DEFAULT,), use_container_width=True)

# 7. Inputs, grouped into three sections
st.subheader("1. Patient")
c1, c2, c3 = st.columns(3)
c1.number_input("Age (years)", min_value=20, max_value=90, key="age")
c2.selectbox("Sex", list(SEX), format_func=SEX.get, key="sex")
c3.selectbox("Fasting blood sugar > 120 mg/dl", list(YES_NO), format_func=YES_NO.get, key="fbs",
             help="Yes = fasting blood sugar above 120 mg/dl")
c1.number_input("Resting blood pressure (mm Hg)", min_value=80, max_value=220, key="trestbps",
                help="Blood pressure at rest, on admission to hospital")
c2.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, key="chol",
                help="Serum cholesterol")

st.subheader("2. Symptoms and resting ECG")
c1, c2 = st.columns(2)
c1.selectbox("Chest pain type", list(CP), format_func=CP.get, key="cp",
             help="Asymptomatic = the patient has no chest pain")
c2.selectbox("Resting ECG", list(RESTECG), format_func=RESTECG.get, key="restecg",
             help="Electrocardiogram result at rest")

st.subheader("3. Exercise test and imaging")
c1, c2 = st.columns(2)
c1.number_input("Maximum heart rate (bpm)", min_value=60, max_value=220, key="thalach",
                help="Highest heart rate reached during the exercise test")
c2.selectbox("Exercise-induced angina", list(YES_NO), format_func=YES_NO.get, key="exang",
             help="Chest pain caused by exercise")
c1.number_input("ST depression (oldpeak)", min_value=0.0, max_value=7.0, step=0.1, key="oldpeak",
                help="How much the ST segment drops during exercise compared to rest")
c2.selectbox("Slope of peak exercise ST", list(SLOPE), format_func=SLOPE.get, key="slope",
             help="Shape of the ST segment at peak exercise")
c1.selectbox("Major vessels coloured (ca)", [0, 1, 2, 3], key="ca",
             help="Number of major blood vessels (0–3) seen on fluoroscopy")
c2.selectbox("Thallium test (thal)", list(THAL), format_func=THAL.get, key="thal",
             help="Thallium stress test: blood flow to the heart muscle")

# 8. Predict
if st.button("Predict", type="primary", use_container_width=True):
    # One row with the same column names as the training data (raw values;
    # the Pipeline does the imputing, log1p, one-hot encoding and scaling)
    X = pd.DataFrame([{name: st.session_state[name] for name in DEFAULT}])
    prob = model.predict_proba(X)[0, 1]     # probability of class 1 (disease)
    pred = model.predict(X)[0]              # 1 if prob >= 0.5

    st.subheader("Result")
    st.metric("Probability of heart disease", f"{prob:.1%}")
    st.progress(float(prob))
    if pred == 1:
        st.error(f"Prediction: Heart disease likely (probability {prob:.1%})")
    else:
        st.success(f"Prediction: No heart disease (probability of disease {prob:.1%})")
    if 0.4 <= prob <= 0.6:
        st.warning("The probability is close to the 50% threshold, so the model is not sure.")

st.caption("Study project, not medical advice.")
