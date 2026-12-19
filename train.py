import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "price"


def read_s3_csv(bucket, key):
    """Читает CSV из S3 и возвращает DataFrame."""
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        aws_access_key_id=os.getenv("KEY_ID"),
        aws_secret_access_key=os.getenv("ACCESS_KEY"),
        region_name="ru-central1",
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])


def prepare_data(df):
    """Выбирает признаки и target, не меняя исходную таблицу."""
    missing = [col for col in FEATURES + [TARGET] if col not in df.columns]
    if missing:
        raise ValueError(f"Отсутствуют обязательные столбцы: {missing}")
    return df[FEATURES].copy(), df[TARGET].copy()


def build_pipeline(n_estimators=100, max_depth=None, min_samples_leaf=1,
                   min_samples_split=2, random_state=42, n_jobs=-1):
    """Тот же Pipeline, что в ДЗ1, с настраиваемыми параметрами леса."""
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            random_state=random_state, n_jobs=n_jobs,
        )),
    ])


def regression_metrics(y_true, y_pred):
    """Метрики регрессии на отложенной выборке."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def save_pipeline(pipeline, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(pipeline, file)


def main():
    print("=== Начало обучения модели ===")
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/listings.csv")
    print("Загрузка данных из S3...")
    df = read_s3_csv(bucket, key)
    print(f"Данные загружены. Размер: {df.shape}")

    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model_pipeline = build_pipeline()
    print("Обучение модели...")
    model_pipeline.fit(X_train, y_train)
    metrics = regression_metrics(y_test, model_pipeline.predict(X_test))

    print("\n--- Метрики на тестовой выборке ---")
    print(f"MAE: {metrics['mae']:.2f}")
    print(f"RMSE: {metrics['rmse']:.2f}")
    print(f"R2: {metrics['r2']:.4f}")

    # Сохранение модели в тот же volume, что в ДЗ1.
    model_path = Path("/app/models/model.pkl")
    save_pipeline(model_pipeline, model_path)
    print(f"Модель сохранена в {model_path}")
    print("=== Обучение успешно завершено ===")


if __name__ == "__main__":
    main()
    print(f"Модель сохранена в {model_path}")
    print("=== Обучение успешно завершено ===")
