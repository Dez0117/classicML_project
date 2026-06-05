from __future__ import annotations

import io
import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

from src.common.config import get_settings
from src.common.logging import get_logger
from src.common.registry import ModelMetadata, ModelRegistry

logger = get_logger(__name__)

DOMAIN_TITLE = "Оценка риска по данным обследования"
DOMAIN_SUBTITLE = "Загрузите данные, обучите модель и получите предсказание в одном интерфейсе."
TARGET_LABELS = {
    0: "высокий риск",
    1: "низкий риск",
}
ALGORITHM_OPTIONS = [
    "hist_gradient_boosting",
    "random_forest",
    "logistic_regression",
    "xgboost",
    "lightgbm",
    "catboost",
]


@dataclass(frozen=True)
class DatasetContext:
    frame: pd.DataFrame
    dataset_path: Path
    target_column: str
    source_label: str

    @property
    def features(self) -> pd.DataFrame:
        return self.frame.drop(columns=[self.target_column], errors="ignore")


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --panel: rgba(255, 252, 248, 0.76);
            --border: rgba(102, 65, 43, 0.16);
            --ink: #1f1814;
            --muted: #715c50;
            --accent: #a64b3c;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(166, 75, 60, 0.14), transparent 28%),
                radial-gradient(circle at 85% 12%, rgba(40, 89, 67, 0.12), transparent 24%),
                linear-gradient(135deg, rgba(255,255,255,0.75) 25%, rgba(255,255,255,0) 25%) 0 0 / 28px 28px,
                linear-gradient(315deg, rgba(255,255,255,0.36) 25%, rgba(255,255,255,0) 25%) 0 0 / 28px 28px,
                linear-gradient(180deg, #f6efe8 0%, #efe6dd 100%);
            color: var(--ink);
        }

        .block-container {
            max-width: 1380px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3 {
            color: var(--ink);
            letter-spacing: -0.02em;
        }

        .hero-shell {
            position: relative;
            overflow: hidden;
            padding: 2rem;
            border-radius: 28px;
            background: linear-gradient(140deg, rgba(255,248,242,0.95), rgba(250,241,234,0.76));
            border: 1px solid var(--border);
            box-shadow: 0 18px 60px rgba(70, 41, 22, 0.08);
            margin-bottom: 1.25rem;
        }

        .hero-shell::before {
            content: "";
            position: absolute;
            inset: -40% auto auto -10%;
            width: 300px;
            height: 300px;
            background: radial-gradient(circle, rgba(166, 75, 60, 0.16), transparent 65%);
        }

        .hero-shell::after {
            content: "";
            position: absolute;
            right: -60px;
            top: -40px;
            width: 220px;
            height: 220px;
            border-radius: 50%;
            border: 1px solid rgba(166, 75, 60, 0.14);
            background: repeating-linear-gradient(
                45deg,
                rgba(255,255,255,0.16),
                rgba(255,255,255,0.16) 8px,
                rgba(166,75,60,0.04) 8px,
                rgba(166,75,60,0.04) 16px
            );
        }

        .eyebrow {
            text-transform: uppercase;
            font-size: 0.78rem;
            letter-spacing: 0.18em;
            color: var(--accent);
            font-weight: 700;
            margin-bottom: 0.6rem;
        }

        .hero-title {
            font-size: 2.6rem;
            line-height: 1.02;
            font-weight: 700;
            max-width: 720px;
            margin-bottom: 0.7rem;
        }

        .hero-copy {
            font-size: 1rem;
            line-height: 1.7;
            color: #715c50;
            max-width: 760px;
        }

        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.75rem;
            margin-top: 1rem;
        }

        .soft-badge {
            padding: 0.58rem 0.9rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.55);
            border: 1px solid rgba(102, 65, 43, 0.12);
            color: var(--ink);
            font-size: 0.88rem;
        }

        .metric-card, .panel-card {
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 24px;
            padding: 1rem 1.1rem;
            box-shadow: 0 10px 34px rgba(70, 41, 22, 0.06);
            backdrop-filter: blur(14px);
        }

        .metric-label {
            color: #715c50;
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
        }

        .metric-value {
            color: var(--ink);
            font-size: 1.7rem;
            font-weight: 700;
            margin-top: 0.2rem;
        }

        .metric-foot, .section-copy {
            color: #715c50;
            font-size: 0.92rem;
        }

        .section-copy {
            margin-top: -0.3rem;
            margin-bottom: 0.8rem;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.55rem;
        }

        .stTabs [data-baseweb="tab"] {
            background: rgba(255,255,255,0.5);
            border: 1px solid var(--border);
            border-radius: 999px;
            padding: 0.55rem 1rem;
        }

        .stTabs [aria-selected="true"] {
            background: rgba(166, 75, 60, 0.12);
            border-color: rgba(166, 75, 60, 0.24);
        }

        div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button {
            background: rgba(40, 89, 67, 0.96);
            color: #fffaf6;
            border: 1px solid rgba(40, 89, 67, 1);
            border-radius: 999px;
            font-weight: 700;
        }

        div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button:hover {
            background: rgba(31, 73, 56, 0.98);
            border-color: rgba(31, 73, 56, 1);
        }

        .inline-note {
            padding: 0.85rem 1rem;
            border-radius: 18px;
            background: rgba(255,255,255,0.45);
            border: 1px dashed rgba(102, 65, 43, 0.16);
            color: #715c50;
        }

        .risk-banner {
            padding: 1rem 1.15rem;
            border-radius: 22px;
            margin-bottom: 0.8rem;
            border: 1px solid rgba(102, 65, 43, 0.12);
            background: rgba(255,255,255,0.58);
        }

        .risk-high {
            background: rgba(166, 75, 60, 0.12);
        }

        .risk-low {
            background: rgba(40, 89, 67, 0.12);
        }

        .banner-title {
            font-weight: 700;
            color: var(--ink);
            margin-bottom: 0.2rem;
        }

        .banner-copy {
            color: #715c50;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def save_uploaded_file(uploaded_file: io.BytesIO) -> Path:
    settings = get_settings()
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_path = settings.uploaded_dataset_dir / f"{timestamp}_{uploaded_file.name}"
    content = uploaded_file.getvalue()
    output_path.write_bytes(content)
    logger.info("Stored uploaded dataset path=%s size=%s", output_path, len(content))
    return output_path


def run_training_job(dataset_path: Path, target_column: str, algorithm: str) -> subprocess.CompletedProcess[str]:
    settings = get_settings()
    compose_file = settings.docker_project_dir / settings.docker_compose_file
    logger.info(
        "Triggering docker compose train job dataset_path=%s target_column=%s algorithm=%s",
        dataset_path,
        target_column,
        algorithm,
    )
    return subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            str(compose_file),
            "run",
            "--rm",
            "-e",
            f"TRAIN_DATASET_PATH={dataset_path.as_posix()}",
            "-e",
            f"TRAIN_TARGET_COLUMN={target_column}",
            "-e",
            f"TRAIN_ALGORITHM={algorithm}",
            "train",
        ],
        cwd=settings.docker_project_dir,
        capture_output=True,
        text=True,
        check=False,
    )


def fetch_health() -> dict[str, Any]:
    settings = get_settings()
    response = requests.get(f"{settings.inference_base_url}/health", timeout=10)
    response.raise_for_status()
    return response.json()


def predict_rows(rows: list[dict[str, object]]) -> dict[str, Any]:
    settings = get_settings()
    response = requests.post(f"{settings.inference_base_url}/predict", json={"rows": rows}, timeout=15)
    response.raise_for_status()
    return response.json()


def reload_model() -> dict[str, Any]:
    settings = get_settings()
    response = requests.post(f"{settings.inference_base_url}/reload-model", timeout=15)
    response.raise_for_status()
    return response.json()


def parse_probabilities(response: dict[str, Any]) -> list[float]:
    probabilities = response.get("probabilities")
    if not probabilities:
        return []
    return [float(value) for value in probabilities]


def resolve_target_index(frame: pd.DataFrame, target_column: str) -> int:
    return frame.columns.get_loc(target_column) if target_column in frame.columns else 0


def load_dataset_context() -> DatasetContext:
    settings = get_settings()
    sample_frame = pd.read_csv(settings.sample_dataset_path)
    uploaded_file = st.file_uploader(
        "Загрузить CSV",
        type=["csv"],
        help="Загрузите CSV с теми же колонками, что и в примере.",
    )

    active_path = settings.sample_dataset_path
    active_frame = sample_frame
    source_label = "Встроенный пример"

    if uploaded_file is not None:
        active_path = save_uploaded_file(uploaded_file)
        active_frame = pd.read_csv(active_path)
        source_label = f"Загруженный файл: {uploaded_file.name}"

    target_column = st.selectbox(
        "Целевая колонка",
        options=active_frame.columns.tolist(),
        index=resolve_target_index(active_frame, settings.train_target_column),
        help="Во встроенном примере: `0` означает высокий риск, `1` означает низкий риск.",
    )
    return DatasetContext(frame=active_frame, dataset_path=active_path, target_column=target_column, source_label=source_label)


def metric_card(label: str, value: str, foot: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(latest_model: ModelMetadata | None) -> None:
    production_label = latest_model.model_version if latest_model else "не загружена"
    algorithm_label = latest_model.algorithm if latest_model else "нет"
    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-title">{DOMAIN_TITLE}</div>
            <div class="hero-copy">{DOMAIN_SUBTITLE}</div>
            <div class="badge-row">
                <div class="soft-badge">Текущая модель: {production_label}</div>
                <div class="soft-badge">Алгоритм: {algorithm_label}</div>
                <div class="soft-badge">Один pipeline для обучения и предсказаний</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_registry_versions() -> list[ModelMetadata]:
    registry = ModelRegistry()
    return registry.list_versions()


def get_latest_production_model() -> ModelMetadata | None:
    registry = ModelRegistry()
    return registry.get_latest_production_model()


def render_registry_snapshot(versions: list[ModelMetadata]) -> None:
    if not versions:
        st.info("В регистре пока нет моделей.")
        return

    latest = versions[-1]
    dataset_info = latest.dataset_info
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Последняя версия модели")
    left, right = st.columns(2)
    with left:
        st.write(f"Версия: `{latest.model_version}`")
        st.write(f"Статус: `{latest.status}`")
        st.write(f"Алгоритм: `{latest.algorithm}`")
        st.write(f"Создана: `{latest.created_at}`")
    with right:
        st.write(f"Датасет: `{dataset_info.get('dataset_path', 'n/a')}`")
        st.write(f"Целевая колонка: `{dataset_info.get('target_column', 'n/a')}`")
        st.write(f"Строк: `{dataset_info.get('row_count', 'n/a')}`")
        st.write(f"Порог: `{dataset_info.get('threshold', 'n/a')}`")
    st.json({"metrics": latest.metrics, "dataset_info": latest.dataset_info})
    st.markdown("</div>", unsafe_allow_html=True)


def render_overview(context: DatasetContext, production_model: ModelMetadata | None) -> None:
    health_status = "unknown"
    try:
        health = fetch_health()
        health_status = str(health.get("status", "unknown"))
    except requests.RequestException as exc:
        logger.warning("Health fetch failed for overview detail=%s", exc)

    metrics = production_model.metrics if production_model else {}
    validation_auc = metrics.get("validation_roc_auc", 0.0) if production_model else 0.0
    high_risk_share = (
        float((context.frame[context.target_column] == 0).mean()) if context.target_column in context.frame.columns else 0.0
    )

    row1 = st.columns(4)
    with row1[0]:
        metric_card("Строк в датасете", f"{len(context.frame):,}", context.source_label)
    with row1[1]:
        metric_card("Число признаков", str(max(len(context.frame.columns) - 1, 0)), "Колонки, которые идут в модель")
    with row1[2]:
        metric_card("Validation ROC AUC", f"{validation_auc:.3f}", production_model.model_version if production_model else "Модели пока нет")
    with row1[3]:
        metric_card("Статус сервиса", health_status, "После загрузки модели ожидается ok")

    row2 = st.columns(2)
    with row2[0]:
        st.markdown(
            """
            <div class="panel-card">
                <h3>Что делает сервис</h3>
                <div class="section-copy">
                    Сервис обучает модель на табличных данных, сохраняет версии моделей и отдает предсказания через API и интерфейс.
                </div>
                <div class="inline-note">Во встроенном примере: <strong>0 = высокий риск</strong>, <strong>1 = низкий риск</strong>.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with row2[1]:
        st.markdown(
            f"""
            <div class="panel-card">
                <h3>Текущий датасет</h3>
                <div class="section-copy">
                    Доля записей с высоким риском: <strong>{high_risk_share:.1%}</strong>.
                </div>
                <div class="inline-note">Для предсказаний и обучения лучше использовать те же колонки, что и в примере.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_dataset_tab(context: DatasetContext) -> None:
    st.subheader("Данные")
    st.caption(context.source_label)
    st.dataframe(context.frame.head(12), use_container_width=True, height=360)
    stats_columns = st.columns(3)
    with stats_columns[0]:
        st.metric("Строк", len(context.frame))
    with stats_columns[1]:
        st.metric("Колонок", len(context.frame.columns))
    with stats_columns[2]:
        st.metric("Пропусков", int(context.frame.isna().sum().sum()))


def render_training_tab(context: DatasetContext, versions: list[ModelMetadata]) -> None:
    st.subheader("Обучение")
    st.markdown(
        '<div class="section-copy">Запустите обучение на встроенном примере или на своем CSV. '
        "Новая модель станет основной, только если пройдет порог по качеству.</div>",
        unsafe_allow_html=True,
    )

    algorithm = st.selectbox("Алгоритм", options=ALGORITHM_OPTIONS, index=0)
    latest = versions[-1] if versions else None
    if latest:
        st.info(
            f"Последняя модель `{latest.model_version}` имеет статус `{latest.status}` и validation ROC AUC "
            f"`{latest.metrics.get('validation_roc_auc', 0.0):.3f}`."
        )

    if st.button("Запустить обучение", type="primary", use_container_width=True):
        with st.spinner("Идет обучение модели..."):
            result = run_training_job(context.dataset_path, context.target_column, algorithm)
        if result.returncode == 0:
            st.success("Обучение завершено.")
            st.code(result.stdout or "Обучение завершилось без вывода.", language="text")
        else:
            st.error("Обучение завершилось с ошибкой.")
            st.code(result.stderr or result.stdout, language="text")


def render_inference_tab(versions: list[ModelMetadata]) -> None:
    st.subheader("Сервис")
    action_columns = st.columns(2)
    with action_columns[0]:
        if st.button("Проверить статус", use_container_width=True):
            try:
                st.json(fetch_health())
            except requests.RequestException as exc:
                logger.exception("Health request failed")
                st.error(str(exc))
    with action_columns[1]:
        if st.button("Перезагрузить модель", use_container_width=True):
            try:
                st.json(reload_model())
            except requests.RequestException as exc:
                logger.exception("Manual reload failed")
                st.error(str(exc))

    render_registry_snapshot(versions)


def render_prediction_banner(prediction: Any, probability: float | None) -> None:
    css_class = "risk-high" if prediction == 0 else "risk-low"
    label = TARGET_LABELS.get(int(prediction), str(prediction))
    probability_text = f"{probability:.3f}" if probability is not None else "н/д"
    st.markdown(
        f"""
        <div class="risk-banner {css_class}">
            <div class="banner-title">Результат: {label}</div>
            <div class="banner-copy">Probability of displayed class: {probability_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_tab(context: DatasetContext) -> None:
    st.subheader("Предсказание")
    default_rows = context.features.head(3).to_dict(orient="records")
    st.markdown(
        '<div class="section-copy">Можно использовать готовый пример ниже или вставить свой JSON.</div>',
        unsafe_allow_html=True,
    )
    payload = st.text_area("JSON для предсказания", value=json.dumps(default_rows, indent=2), height=320)

    if st.button("Получить предсказание", use_container_width=True):
        try:
            rows = json.loads(payload)
            if not isinstance(rows, list):
                raise ValueError("Нужен JSON-массив объектов")
            response = predict_rows(rows)
            predictions = response.get("predictions", [])
            probabilities = parse_probabilities(response)
            if predictions:
                render_prediction_banner(predictions[0], probabilities[0] if probabilities else None)
            st.json(response)
        except json.JSONDecodeError as exc:
            st.error(f"Некорректный JSON: {exc}")
        except ValueError as exc:
            st.error(str(exc))
        except requests.RequestException as exc:
            logger.exception("Prediction request failed")
            st.error(str(exc))


def main() -> None:
    settings = get_settings()
    st.set_page_config(page_title=DOMAIN_TITLE, layout="wide")
    inject_styles()

    versions = get_registry_versions()
    production_model = get_latest_production_model()
    render_hero(production_model)

    sidebar = st.sidebar
    sidebar.title("Сессия")
    sidebar.caption("Локальная работа с моделью")
    sidebar.write(f"Пример данных: `{settings.sample_dataset_path}`")
    sidebar.write(f"Модели: `{settings.model_artifact_dir}`")
    sidebar.write(f"Метаданные: `{settings.model_metadata_dir}`")

    context = load_dataset_context()
    render_overview(context, production_model)

    overview_tab, dataset_tab, training_tab, inference_tab, prediction_tab = st.tabs(
        ["Обзор", "Данные", "Обучение", "Сервис", "Предсказание"]
    )

    with overview_tab:
        render_overview(context, production_model)
    with dataset_tab:
        render_dataset_tab(context)
    with training_tab:
        render_training_tab(context, versions)
    with inference_tab:
        render_inference_tab(versions)
    with prediction_tab:
        render_prediction_tab(context)


if __name__ == "__main__":
    main()
