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


def read_s3_csv(bucket, key):
    """Читает CSV из S3 и возвращает DataFrame."""
    # Ключи берутся из переменных окружения (передаются через Docker)
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        aws_access_key_id=os.getenv("KEY_ID"),
        aws_secret_access_key=os.getenv("ACCESS_KEY"),
        region_name="ru-central1",
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])


def main():
    print("=== Начало обучения модели ===")
    S3_BUCKET = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    S3_KEY = os.getenv("S3_KEY", "prepared/listings.csv")
    print("Загрузка данных из S3...")
    df = read_s3_csv(S3_BUCKET, S3_KEY)
    print(f"Данные загружены. Размер: {df.shape}")

    df_clean = df.drop(columns=['listing_id', 'snapshot_date'], errors='ignore')
    X = df_clean.drop(columns=['price'])
    y = df_clean['price']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_features = ['latitude', 'longitude', 'accommodates', 'bathrooms',
                        'bedrooms', 'beds', 'minimum_nights']
    categorical_features = ['neighbourhood_cleansed', 'property_type', 'room_type']

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(
            n_estimators=100,
            max_depth=None,
            min_samples_leaf=1,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1
        ))
    ])

    print("Обучение модели...")
    model_pipeline.fit(X_train, y_train)

    y_pred = model_pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\n--- Метрики на тестовой выборке ---")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2: {r2:.4f}")

    # Сохранение модели в volume (в папку /app/models)
    model_dir = Path("/app/models")
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(model_pipeline, f)

    print(f"Модель сохранена в {model_path}")
    print("=== Обучение успешно завершено ===")

if __name__ == "__main__":
    main()