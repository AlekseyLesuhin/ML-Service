ML Service: Diamond Price Prediction
Описание проекта
ML Service — это сервис для обучения, хранения и использования модели машинного обучения для прогнозирования стоимости бриллиантов.
Проект реализует полный цикл работы ML-модели:
•	загрузка и предобработка данных;
•	обучение модели XGBoost;
•	оценка качества модели;
•	валидация модели перед публикацией;
•	сохранение модели в реестре моделей (Model Registry);
•	автоматическое обновление модели в сервисе прогнозирования (Hot Swap);
•	предоставление REST API для получения предсказаний.

Используемый датасет
В проекте используется датасет Diamonds.
Целевая переменная:
•	price — стоимость бриллианта в долларах США.
Признаки:
•	carat — вес бриллианта;
•	cut — качество огранки;
•	color — цвет;
•	clarity — чистота;
•	depth — глубина;
•	table — ширина площадки.
Колонки:
•	x
•	y
•	z
удаляются на этапе предобработки из-за мультиколлинеарности.

Архитектура проекта
                 Training Pipeline
                         |
                         v
                +----------------+
                | Model Registry |
                +----------------+
                         |
                   Hot Swap
                         |
                         v
                +----------------+
                |   FastAPI API  |
                +----------------+
                         |
                         v
                    Prediction

Стек технологий
•	Python 3.12
•	FastAPI
•	XGBoost
•	Scikit-Learn
•	Pandas
•	NumPy
•	Category Encoders
•	Joblib
•	Loguru
•	Pydantic
•	Pydantic Settings
•	Uvicorn
•	Docker
•	Docker Compose
•	uv

Структура проекта
ml_service/

├── data/
│
├── model_registry/
│   ├── archive/
│   ├── current/
│   └── metadata/
│
├── src/
│   │
│   ├── common/
│   │   ├── config/
│   │   ├── logger/
│   │   ├── preprocessing/
│   │   └── schemas/
│   │
│   ├── inference/
│   │   ├── api/
│   │   └── services/
│   │
│   ├── registry/
│   │
│   └── training/
│       ├── data_loader/
│       ├── deploy/
│       ├── evaluator/
│       ├── trainer/
│       └── validator/
│
├── Dockerfile.inference
├── Dockerfile.training
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
└── .env

Обучение модели
Для обучения используется модель:
XGBoost Regressor
Гиперпараметры модели:
subsample = 0.80
n_estimators = 800
min_child_weight = 3
max_depth = 9
learning_rate = 0.03
colsample_bytree = 1.00
Для подготовки данных используется Pipeline из Scikit-Learn:
•	StandardScaler
•	OneHotEncoder
•	TargetEncoder
•	ColumnTransformer
•	XGBoost
В реестр моделей сохраняется весь обученный Pipeline.

Model Registry
Model Registry отвечает за:
•	хранение текущей версии модели;
•	хранение архива моделей;
•	хранение метаданных модели;
•	загрузку модели для inference-сервиса.
Структура:
model_registry/

├── archive/
├── current/
└── metadata/

Inference Service
Inference Service реализован на FastAPI.
Доступные эндпоинты:
Проверка состояния сервиса
GET /health
Ответ:
{
  "status": "ok"
}
Получение предсказания
POST /predict
Пример запроса:
{
  "carat": 0.7,
  "cut": "Ideal",
  "color": "E",
  "clarity": "SI1",
  "depth": 61.5,
  "table": 55
}
Пример ответа:
{
  "prediction": 3285.42
}
Перезагрузка модели
POST /reload-model
Используется механизмом Hot Swap.

Hot Swap
После успешного обучения новая модель автоматически:
1.	сохраняется в Model Registry;
2.	копируется в папку current;
3.	отправляется запрос в Inference Service;
4.	сервис загружает новую модель без перезапуска приложения.

Конфигурация
Настройки проекта находятся в файле .env.
Пример:
MODEL_NAME=xgboost
MODEL_VERSION=latest

MODEL_REGISTRY_PATH=./model_registry

METRIC_THRESHOLD=0.9

LOG_LEVEL=INFO

INFERENCE_HOST=0.0.0.0
INFERENCE_PORT=8000
INFERENCE_URL=http://127.0.0.1:8000

Запуск обучения
python -m src.training.main

Запуск сервиса прогнозирования
uvicorn src.inference.main:app --reload
Swagger UI:
http://127.0.0.1:8000/docs
