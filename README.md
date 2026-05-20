# ClassicML Project

Небольшой production-like проект для classic ML на табличных данных.

Сейчас он собран вокруг задачи оценки риска по данным обследования молочной железы:
- есть обучение модели
- есть inference API
- есть простой model registry
- есть Streamlit UI для локальной работы

Это не медицинская система и не инструмент для постановки диагноза. Это локальный инженерный demo-проект, в котором удобно показать полный ML workflow: данные -> обучение -> регистрация модели -> деплой -> предсказание.

## Что делает проект

Проект берет CSV с табличными признаками, обучает classic ML модель, сохраняет ее в локальный registry и отдает предсказания через FastAPI.

В демо используется датасет Wisconsin Breast Cancer, сохраненный локально в CSV.

Во встроенном примере:
- `0` = высокий риск
- `1` = низкий риск

Поддерживаемые алгоритмы:
- `hist_gradient_boosting`
- `random_forest`
- `logistic_regression`
- `xgboost`
- `lightgbm`
- `catboost`

По умолчанию используется `HistGradientBoostingClassifier`.

## Как это устроено

В проекте есть три основных сервиса:

- `train` запускается по требованию, читает CSV, обучает модель, считает метрики и регистрирует новую версию
- `inference` работает постоянно, при старте загружает текущую production-модель и отвечает на запросы
- `streamlit-ui` дает локальный интерфейс для загрузки CSV, запуска обучения и вызова prediction

Отдельно есть локальный `model_registry`:
- `model_registry/models` хранит артефакты моделей
- `model_registry/metadata` хранит JSON-метаданные по версиям

Важный момент: preprocessing общий для train и inference. Он сериализуется вместе с моделью внутри одного sklearn pipeline. За счет этого train и serving используют один и тот же артефакт.

## Структура проекта

```text
classicml-project/
|-- data/
|   |-- raw/
|   |-- processed/
|   `-- samples/
|-- model_registry/
|   |-- metadata/
|   `-- models/
|-- src/
|   |-- common/
|   |-- inference/
|   |-- train/
|   `-- ui/
|-- tests/
|-- .dockerignore
|-- .env.example
|-- .gitignore
|-- docker-compose.yml
|-- pyproject.toml
|-- uv.lock
`-- README.md
```

## Установка `uv`

Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

macOS/Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Подготовка

```powershell
Copy-Item .env.example .env
uv sync --extra dev
```

## Запуск inference и UI

```powershell
docker compose up --build inference streamlit-ui
```

После запуска:
- UI: `http://localhost:8501`
- API: `http://localhost:8000`

## Запуск обучения вручную

```powershell
docker compose run --rm train
```

Если нужен свой датасет или другой алгоритм:

```powershell
docker compose run --rm -e TRAIN_DATASET_PATH=data/raw/uploads/custom.csv -e TRAIN_TARGET_COLUMN=target -e TRAIN_ALGORITHM=random_forest train
```

## Как работать через UI

- открыть UI
- посмотреть встроенный sample CSV
- при необходимости загрузить свой CSV
- выбрать target column
- выбрать алгоритм
- запустить обучение
- посмотреть текущую модель и метрики
- отправить данные на prediction
- при необходимости вручную перезагрузить модель в inference

## Inference API

Проверка сервиса:

```bash
curl http://localhost:8000/health
```

Предсказание:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "rows": [
      {
        "mean radius": 17.99,
        "mean texture": 10.38,
        "mean perimeter": 122.8,
        "mean area": 1001.0,
        "mean smoothness": 0.1184,
        "mean compactness": 0.2776,
        "mean concavity": 0.3001,
        "mean concave points": 0.1471,
        "mean symmetry": 0.2419,
        "mean fractal dimension": 0.07871,
        "radius error": 1.095,
        "texture error": 0.9053,
        "perimeter error": 8.589,
        "area error": 153.4,
        "smoothness error": 0.006399,
        "compactness error": 0.04904,
        "concavity error": 0.05373,
        "concave points error": 0.01587,
        "symmetry error": 0.03003,
        "fractal dimension error": 0.006193,
        "worst radius": 25.38,
        "worst texture": 17.33,
        "worst perimeter": 184.6,
        "worst area": 2019.0,
        "worst smoothness": 0.1622,
        "worst compactness": 0.6656,
        "worst concavity": 0.7119,
        "worst concave points": 0.2654,
        "worst symmetry": 0.4601,
        "worst fractal dimension": 0.1189
      }
    ]
  }'
```

Перезагрузка текущей production-модели:

```bash
curl -X POST http://localhost:8000/reload-model
```

## Тесты

```powershell
uv run pytest
```

Сейчас есть тесты на:
- preprocessing
- model registry
- inference schemas
- prediction service

## Как работает model registry

Когда train заканчивает работу:

- модель сохраняется в `model_registry/models`
- метаданные сохраняются в `model_registry/metadata`
- если метрики не проходят порог, версия получает статус `rejected`
- если метрики проходят порог, версия получает статус `production`
- предыдущая production-модель переводится в `archived`
- после этого train вызывает `POST /reload-model` у inference

Поддерживаемые статусы:
- `candidate`
- `validated`
- `production`
- `rejected`
- `archived`

## Как добавить новый алгоритм

Нужно расширить фабрику моделей в [src/train/train.py](/c:/master/classicML_project/src/train/train.py).

Главное условие: estimator должен быть sklearn-compatible, чтобы его можно было встроить в общий pipeline.

Если для нового алгоритма нужна особая логика валидации или promotion, это место тоже находится в `src/train/train.py`.

## Ограничения

- проект сейчас заточен под binary classification
- логика promotion завязана на `validation_roc_auc`
- UI для локального сценария простой и не заменяет отдельную админку
- запуск обучения из UI в Docker опирается на доступ к Docker socket
- текущий medical use case нужен только как demo domain, а не как реальный clinical workflow
