# Run ONCE on your laptop: builds the same Logistic Regression Pipeline as in Week 3
# and saves it to model.joblib. The app only loads this file; it never retrains.
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.linear_model import LogisticRegression

COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

df = pd.read_csv("processed.cleveland.data", header=None, names=COLS, na_values="?")
X = df.drop(columns=["num"])
y = (df["num"] > 0).astype(int)          # 0 = no disease, 1-4 = disease

# Same split as Week 2 and Week 3
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Same preprocessing as Week 3 (inside the Pipeline, so the app can send raw values)
preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), ["age", "trestbps", "chol", "thalach"]),
    ("ca", make_pipeline(SimpleImputer(strategy="most_frequent"), StandardScaler()), ["ca"]),
    ("oldpeak", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                              StandardScaler()), ["oldpeak"]),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), ["cp", "restecg", "slope"]),
    ("thal", make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(handle_unknown="ignore")), ["thal"]),
    ("binary", "passthrough", ["sex", "fbs", "exang"]),
])

model = Pipeline([("prep", preprocessor), ("model", LogisticRegression(max_iter=1000))])
model.fit(X_train, y_train)

print("Test accuracy:", round(model.score(X_test, y_test), 3))   # should be 0.82, as in Week 3
joblib.dump(model, "model.joblib")
print("Saved model.joblib")
