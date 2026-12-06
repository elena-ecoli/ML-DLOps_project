# Airbnb Price Prediction (MLOps Educational Project)

## Project Overview
Учебный пет-проект по предсказанию цен на жильё Airbnb. Реализация полного MLOps-пайплайна: чтение данных из S3, обучение sklearn Pipeline, упаковка в Docker, развёртывание FastAPI-сервиса.

## Структура репозитория

```text
.
├── 01_training.ipynb       # Ноутбук: EDA, чтение из S3, обучение базовой модели
├── 02_pipeline.ipynb       # Ноутбук: создание sklearn Pipeline и сохранение model.pkl
├── train.py                # Продакшн-скрипт: обучение пайплайна (используется в Docker)
├── api.py                  # FastAPI-приложение для инференса
├── api_common.py           # Вспомогательные константы и функции для API
├── Dockerfile.train        # Dockerfile для контейнера обучения
├── Dockerfile.api          # Dockerfile для контейнера API
├── compose.yaml            # Оркестрация контейнеров (обучение + API)
├── requirements.txt        # Зависимости Python
├── .env.example            # Шаблон переменных окружения (без секретов)
└── README.md               # Документация
```

## Данные и переменные окружения
Данные хранятся в S3-совместимом облаке (Yandex Cloud). Ноутбуки и скрипт train.py читают их напрямую через boto3, не требуя ручного скачивания.<br>
Для доступа к данным необходимо создать файл .env в корне проекта (на основе .env.example) и заполнить следующие переменные:<br>

`KEY_ID=key_id_из_yandex_cloud
ACCESS_KEY=access_key_из_yandex_cloud`

## Установка зависимостей
Для локального запуска ноутбуков и тестов:
`pip install -r requirements.txt`

## Работа с ноутбуками
Проект включает два исследовательских ноутбука. Они запускаются последовательно сверху вниз:

1. 01_training.ipynb:
  - Загружает данные из S3 (с fallback на локальный файл).
  - Выполняет предварительную обработку (удаление выбросов, кодирование категорий).
  - Обучает RandomForestRegressor.
  - Выводит метрики (MAE, RMSE, R²).

2. 02_pipeline.ipynb:
  - Инкапсулирует всю предобработку и модель в единый sklearn.pipeline.Pipeline (с использованием ColumnTransformer).
  - Обучает пайплайн и сохраняет его в model.pkl через pickle.
  - Демонстрирует загрузку пайплайна и получение предсказаний без переобучения.

## Docker и Docker Compose
Проект использует docker compose для имитации полноценного MLOps-пайплайна (сначала обучение, затем сервис).

1. Сервис train (Docker Batch)
Запускает скрипт train.py, который:
  - Скачивает данные из S3.
  - Обучает пайплайн.
  - Сохраняет файл model.pkl в папку ./models на вашем компьютере (через Docker Volume).
  - Завершает работу с кодом 0.

2. Сервис api (FastAPI)
Запускается только после успешного завершения train.
  - Загружает model.pkl из той же папки ./models.
  - Принимает HTTP-запросы и возвращает предсказания.

Запуск всего пайплайна:
В терминале (из корневой папки проекта) выполните:
`docker compose up --build`
После того как контейнер train завершится (вы увидите метрики в логах), запустится API. Оно будет доступно по адресу: [http://localhost:8000/docs](http://localhost:8000/docs).

## Использование API
Swagger UI (Интерактивная документация)
Откройте в браузере: [http://localhost:8000/docs](http://localhost:8000/docs)
Там вы сможете протестировать оба эндпоинта (/predict и /predict-batch) прямо из интерфейса.

Пример запроса (cURL или Postman)
`POST http://localhost:8000/predict`

Request Body (JSON):
`json
{
  "latitude": 51.5111,
  "longitude": -0.19825,
  "accommodates": 2,
  "bathrooms": 1.0,
  "bedrooms": 1.0,
  "beds": 1.0,
  "minimum_nights": 4.0,
  "neighbourhood_cleansed": "Kensington and Chelsea",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}`

Response (JSON):
`json
{
  "predicted_price": 251.75,
  "model_version": "1.0.0"
}`

Дополнительные эндпоинты
`GET /health`: Проверка статуса сервера и факта загрузки модели
`POST /predict-batch`: Пакетное предсказание для списка объектов

## Безопасность
Реальные ключи доступа к S3 хранятся только в локальном файле .env и передаются в Docker через env_file. Они не попадают в Git или Docker-образ.

Файлы моделей (.pkl) и данные (.csv) исключены из репозитория через .gitignore.
