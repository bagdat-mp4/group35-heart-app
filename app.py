import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️", layout="centered")


# 1. Load the saved Pipeline once (it is NOT retrained in the app)
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()

def tr(en, ru):
    """Return the English or the Russian text (RU is set by the language switch below)."""
    return ru if RU else en


# 2. Text labels shown to the user -> numeric codes used by the model
#    (each label is a pair: English, Russian)
CP = {1: ("Typical angina", "Типичная стенокардия"),
      2: ("Atypical angina", "Атипичная стенокардия"),
      3: ("Non-anginal pain", "Неангинозная боль"),
      4: ("Asymptomatic (no chest pain)", "Бессимптомно (нет боли в груди)")}
RESTECG = {0: ("Normal", "Норма"),
           1: ("ST-T wave abnormality", "Изменения ST-T"),
           2: ("Left ventricular hypertrophy", "Гипертрофия левого желудочка")}
SLOPE = {1: ("Upsloping", "Восходящий"), 2: ("Flat", "Плоский"), 3: ("Downsloping", "Нисходящий")}
THAL = {3: ("Normal", "Норма"), 6: ("Fixed defect", "Стойкий дефект"),
        7: ("Reversible defect", "Обратимый дефект")}
YES_NO = {0: ("No", "Нет"), 1: ("Yes", "Да")}
SEX = {0: ("Female", "Женский"), 1: ("Male", "Мужской")}


def show(labels):
    """Function for format_func: code -> label in the chosen language."""
    return lambda code: tr(*labels[code])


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


def keep_values():
    # The labels change with the language, so we save the patient's values again;
    # otherwise the drop-down lists would go back to their first option.
    for name in DEFAULT:
        st.session_state[name] = st.session_state[name]


# 4. Language: English or Russian. Only the text on the screen changes;
#    the model gets the same numbers in both languages.
lang = st.radio("Language / Язык", ["English", "Русский"], horizontal=True, key="lang",
                on_change=keep_values)
RU = lang == "Русский"


# 5. Sidebar: short facts about the model (for the demo)
with st.sidebar:
    st.header(tr("About the model", "О модели"))
    st.markdown(tr(
        "- **Data:** UCI Cleveland Heart Disease, 303 patients, 13 features\n"
        "- **Target:** heart disease (num > 0) vs no disease\n"
        "- **Model:** Logistic Regression in a scikit-learn Pipeline "
        "(imputing, log1p, one-hot encoding, scaling)\n"
        "- **Cross-validation accuracy:** 0.855\n"
        "- **Test recall:** 0.875 (found 28 of 32 sick patients)\n"
        "- **Threshold:** probability ≥ 50% → disease",
        "- **Данные:** UCI Cleveland Heart Disease, 303 пациента, 13 признаков\n"
        "- **Цель:** болезнь сердца (num > 0) или нет\n"
        "- **Модель:** Logistic Regression в scikit-learn Pipeline "
        "(заполнение пропусков, log1p, one-hot encoding, масштабирование)\n"
        "- **Accuracy на кросс-валидации:** 0.855\n"
        "- **Recall на тесте:** 0.875 (нашла 28 из 32 больных)\n"
        "- **Порог:** вероятность ≥ 50% → болезнь",
    ))
    st.caption(tr("Group 35 · Introduction to Machine Learning",
                  "Группа 35 · Introduction to Machine Learning"))

# 6. Title and description
st.title(tr("❤️ Heart Disease Predictor", "❤️ Прогноз болезни сердца"))
st.write(tr(
    "Enter a patient's clinical data and press **Predict** to see whether heart disease is likely. "
    "The model is a Logistic Regression trained on the UCI Cleveland Heart Disease dataset (303 patients).",
    "Введите клинические данные пациента и нажмите **Предсказать**, чтобы узнать, вероятна ли болезнь сердца. "
    "Модель — Logistic Regression, обученная на датасете UCI Cleveland Heart Disease (303 пациента).",
))

# 7. Buttons that fill the form with a real example patient
st.write(tr("**Try an example patient:**", "**Попробуйте пример пациента:**"))
b1, b2, b3 = st.columns(3)
b1.button(tr("🟢 Healthy example", "🟢 Здоровый пример"), on_click=fill, args=(HEALTHY,),
          use_container_width=True)
b2.button(tr("🔴 Sick example", "🔴 Больной пример"), on_click=fill, args=(SICK,),
          use_container_width=True)
b3.button(tr("↺ Reset", "↺ Сбросить"), on_click=fill, args=(DEFAULT,), use_container_width=True)

# 8. Inputs, grouped into three sections
st.subheader(tr("1. Patient", "1. Пациент"))
c1, c2, c3 = st.columns(3)
c1.number_input(tr("Age (years)", "Возраст (лет)"), min_value=20, max_value=90, key="age")
c2.selectbox(tr("Sex", "Пол"), list(SEX), format_func=show(SEX), key="sex")
c3.selectbox(tr("Fasting blood sugar > 120 mg/dl", "Сахар натощак > 120 мг/дл"), list(YES_NO),
             format_func=show(YES_NO), key="fbs",
             help=tr("Yes = fasting blood sugar above 120 mg/dl",
                     "Да = сахар в крови натощак выше 120 мг/дл"))
c1.number_input(tr("Resting blood pressure (mm Hg)", "Давление в покое (мм рт. ст.)"),
                min_value=80, max_value=220, key="trestbps",
                help=tr("Blood pressure at rest, on admission to hospital",
                        "Давление в покое при поступлении в больницу"))
c2.number_input(tr("Cholesterol (mg/dl)", "Холестерин (мг/дл)"), min_value=100, max_value=600,
                key="chol", help=tr("Serum cholesterol", "Холестерин в сыворотке крови"))

st.subheader(tr("2. Symptoms and resting ECG", "2. Симптомы и ЭКГ в покое"))
c1, c2 = st.columns(2)
c1.selectbox(tr("Chest pain type", "Тип боли в груди"), list(CP), format_func=show(CP), key="cp",
             help=tr("Asymptomatic = the patient has no chest pain",
                     "Бессимптомно = у пациента нет боли в груди"))
c2.selectbox(tr("Resting ECG", "ЭКГ в покое"), list(RESTECG), format_func=show(RESTECG),
             key="restecg",
             help=tr("Electrocardiogram result at rest", "Результат электрокардиограммы в покое"))

st.subheader(tr("3. Exercise test and imaging", "3. Нагрузочный тест и визуализация"))
c1, c2 = st.columns(2)
c1.number_input(tr("Maximum heart rate (bpm)", "Максимальный пульс (уд/мин)"),
                min_value=60, max_value=220, key="thalach",
                help=tr("Highest heart rate reached during the exercise test",
                        "Самый высокий пульс во время нагрузочного теста"))
c2.selectbox(tr("Exercise-induced angina", "Стенокардия при нагрузке"), list(YES_NO),
             format_func=show(YES_NO), key="exang",
             help=tr("Chest pain caused by exercise", "Боль в груди, вызванная нагрузкой"))
c1.number_input(tr("ST depression (oldpeak)", "Депрессия ST (oldpeak)"),
                min_value=0.0, max_value=7.0, step=0.1, key="oldpeak",
                help=tr("How much the ST segment drops during exercise compared to rest",
                        "Насколько опускается сегмент ST при нагрузке по сравнению с покоем"))
c2.selectbox(tr("Slope of peak exercise ST", "Наклон сегмента ST на пике нагрузки"), list(SLOPE),
             format_func=show(SLOPE), key="slope",
             help=tr("Shape of the ST segment at peak exercise",
                     "Форма сегмента ST на пике нагрузки"))
c1.selectbox(tr("Major vessels coloured (ca)", "Окрашенные крупные сосуды (ca)"), [0, 1, 2, 3],
             key="ca",
             help=tr("Number of major blood vessels (0–3) seen on fluoroscopy",
                     "Число крупных сосудов (0–3), видимых на флюороскопии"))
c2.selectbox(tr("Thallium test (thal)", "Таллиевый тест (thal)"), list(THAL),
             format_func=show(THAL), key="thal",
             help=tr("Thallium stress test: blood flow to the heart muscle",
                     "Таллиевый стресс-тест: кровоток в сердечной мышце"))

# 9. Predict
if st.button(tr("Predict", "Предсказать"), type="primary", use_container_width=True):
    # One row with the same column names as the training data (raw values;
    # the Pipeline does the imputing, log1p, one-hot encoding and scaling)
    X = pd.DataFrame([{name: st.session_state[name] for name in DEFAULT}])
    prob = model.predict_proba(X)[0, 1]     # probability of class 1 (disease)
    pred = model.predict(X)[0]              # 1 if prob >= 0.5

    st.subheader(tr("Result", "Результат"))
    st.metric(tr("Probability of heart disease", "Вероятность болезни сердца"), f"{prob:.1%}")
    st.progress(float(prob))
    if pred == 1:
        st.error(tr(f"Prediction: Heart disease likely (probability {prob:.1%})",
                    f"Прогноз: болезнь сердца вероятна (вероятность {prob:.1%})"))
    else:
        st.success(tr(f"Prediction: No heart disease (probability of disease {prob:.1%})",
                      f"Прогноз: болезни сердца нет (вероятность болезни {prob:.1%})"))
    if 0.4 <= prob <= 0.6:
        st.warning(tr("The probability is close to the 50% threshold, so the model is not sure.",
                      "Вероятность близка к порогу 50%, поэтому модель не уверена."))

st.caption(tr("Study project, not medical advice.", "Учебный проект, не медицинская рекомендация."))
