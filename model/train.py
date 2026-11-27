"""Скрипт обучения модели прогнозирования цен на жильё."""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

DATA_PATH = "data/data.csv"
MODEL_DIR = "models"

# ── Загрузка данных ──────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()
df = df.rename(columns={"Price": "price"})

target = "price"
feature_cols = [
    "Apartment type",
    "Metro station",
    "Minutes to metro",
    "Region",
    "Number of rooms",
    "Area",
    "Living area",
    "Kitchen area",
    "Floor",
    "Number of floors",
    "Renovation",
]

X = df[feature_cols]
y = df[target]

# ── Разделение на train / test ───────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Категориальные признаки ──────────────────────────────────────────
categorical_cols = [
    "Apartment type",
    "Metro station",
    "Region",
    "Renovation",
]

# ── Числовые признаки ────────────────────────────────────────────────
numerical_cols = [
    "Minutes to metro",
    "Number of rooms",
    "Area",
    "Living area",
    "Kitchen area",
    "Floor",
    "Number of floors",
]

# ── Preprocessing ────────────────────────────────────────────────────
preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), numerical_cols),
        (
            "cat",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "encoder",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                        ),
                    ),
                ]
            ),
            categorical_cols,
        ),
    ],
    remainder="drop",
)

# ── Модель ───────────────────────────────────────────────────────────
model = GradientBoostingRegressor(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    random_state=42,
)

# ── Pipeline ─────────────────────────────────────────────────────────
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ]
)

# ── Обучение ─────────────────────────────────────────────────────────
print("Training...")
pipeline.fit(X_train, y_train)

# ── Оценка ───────────────────────────────────────────────────────────
y_pred = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nResults on test set:")
print(f"  MAE  : {mae:,.0f}")
print(f"  RMSE : {rmse:,.0f}")
print(f"  R2   : {r2:.4f}")

# ── Сохранение ───────────────────────────────────────────────────────
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(pipeline, os.path.join(MODEL_DIR, "house_price_model.joblib"))
print(f"\nModel saved to {MODEL_DIR}/house_price_model.joblib")

# ── Feature importance ───────────────────────────────────────────────
feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
importances = pipeline.named_steps["model"].feature_importances_

importance_df = pd.DataFrame(
    {"feature": feature_names, "importance": importances}
).sort_values("importance", ascending=False)

print("\nFeature importance:")
print(importance_df.to_string(index=False))
