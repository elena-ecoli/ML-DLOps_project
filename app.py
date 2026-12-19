"""ДЗ2: анализ распределений прогнозируемых цен Airbnb."""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
PRICE_COLUMN = "predicted_price"


def read_predictions(file):
    """Проверяем формат CSV с прогнозами, не обучая модель."""
    df = pd.read_csv(file)
    if df.empty:
        raise ValueError("CSV не содержит строк.")
    if PRICE_COLUMN not in df:
        raise ValueError(f"В CSV отсутствует столбец {PRICE_COLUMN}.")
    predictions = pd.to_numeric(df[PRICE_COLUMN], errors="coerce")
    if predictions.isna().any() or not np.isfinite(predictions.to_numpy()).all():
        raise ValueError("Все предсказания должны быть конечными числами без пропусков.")
    if (predictions < 0).any():
        raise ValueError("Предсказанные цены не могут быть отрицательными.")
    return df.assign(predicted_price=predictions.astype(float))


def describe(values):
    return {
        "Объектов": len(values),
        "Среднее": values.mean(),
        "Медиана": values.median(),
        "Стандартное отклонение": values.std(ddof=0),
        "Минимум": values.min(),
        "Максимум": values.max(),
        "P25": values.quantile(0.25),
        "P75": values.quantile(0.75),
        "P95": values.quantile(0.95),
    }


def histogram_data(reference, current, n_bins):
    # Общие границы и нормировка для сравнения выборок разного размера.
    edges = np.histogram_bin_edges(np.concatenate([reference, current]), bins=n_bins)
    frames = []
    for label, series in [("Базовая", reference), ("Новая", current)]:
        counts, _ = np.histogram(series, bins=edges)
        frames.append(pd.DataFrame({
            "lower": edges[:-1], "upper": edges[1:], "count": counts,
            "share": counts / len(series), "sample": label,
        }))
    return pd.concat(frames, ignore_index=True)


def quantile_data(reference, current):
    quantiles = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    frames = []
    for label, series in [("Базовая", reference), ("Новая", current)]:
        frames.append(pd.DataFrame({
            "percentile": [int(q * 100) for q in quantiles],
            "price": series.quantile(quantiles).to_numpy(),
            "sample": label,
        }))
    return pd.concat(frames, ignore_index=True)


def describe_source(df):
    if "snapshot_date" in df:
        dates = df["snapshot_date"].dropna().astype(str).unique()
        if len(dates) == 1:
            return f"Дата снимка: {dates[0]}"
        if len(dates) > 1:
            return f"Дат снимков: {len(dates)}"
    return "Дата снимка не указана."


def main():
    st.set_page_config(page_title="Airbnb — анализ прогнозов", layout="wide")
    st.title("Airbnb — анализ предсказанных цен")
    st.caption("Сравнение базовой и новой выборок прогнозов одной модели.")

    with st.sidebar:
        st.header("Данные")
        reference_file = st.file_uploader("Базовая выборка (CSV)", type=["csv"], key="ref")
        current_file = st.file_uploader("Новая выборка (CSV)", type=["csv"], key="cur")
        st.caption("Обязательный столбец: predicted_price. Необязательный: snapshot_date.")
        n_bins = st.slider("Число интервалов гистограммы", 10, 60, 30, 5)

    # Встроенные примеры — реальные прогнозы notebook 03_mlflow.ipynb.
    try:
        ref_df = read_predictions(
            reference_file if reference_file is not None else ROOT / "examples" / "reference.csv"
        )
        cur_df = read_predictions(
            current_file if current_file is not None else ROOT / "examples" / "current.csv"
        )
    except (ValueError, OSError, UnicodeError, pd.errors.ParserError) as error:
        st.error(f"Не удалось загрузить CSV: {error}")
        st.stop()

    for label, df, uploaded in [
        ("Базовая", ref_df, reference_file), ("Новая", cur_df, current_file)
    ]:
        origin = uploaded.name if uploaded is not None else "реальные прогнозы из 03_mlflow.ipynb"
        st.caption(f"{label}: {origin}. {describe_source(df)}")

    ref, cur = ref_df[PRICE_COLUMN], cur_df[PRICE_COLUMN]
    ref_stats, cur_stats = describe(ref), describe(cur)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Базовая: объекты", f"{len(ref):,}".replace(",", " "))
    c2.metric("Новая: объекты", f"{len(cur):,}".replace(",", " "))
    c3.metric("Новая: средняя цена", f"{cur.mean():.2f}", f"{cur.mean()-ref.mean():+.2f}", delta_color="off")
    c4.metric("Новая: медиана", f"{cur.median():.2f}", f"{cur.median()-ref.median():+.2f}", delta_color="off")
    st.caption("Цены — в единицах исходного датасета; изменения показаны относительно базовой выборки.")

    stats = pd.DataFrame({"Базовая": ref_stats, "Новая": cur_stats})
    stats["Изменение"] = stats["Новая"] - stats["Базовая"]
    st.subheader("Описательная статистика")
    st.dataframe(stats.round(2), width="stretch")

    color = alt.Color("sample:N", title="Выборка",
                      scale=alt.Scale(domain=["Базовая", "Новая"],
                                      range=["#4169A1", "#D4813B"]))
    st.subheader("Распределения прогнозов")
    hist = alt.Chart(histogram_data(ref, cur, n_bins)).mark_bar(opacity=0.55).encode(
        x=alt.X("lower:Q", bin="binned", title="Предсказанная цена"),
        x2="upper:Q",
        y=alt.Y("share:Q", title="Доля объектов", axis=alt.Axis(format=".0%"),
                stack=None),
        color=color,
        tooltip=[
            alt.Tooltip("sample:N", title="Выборка"),
            alt.Tooltip("lower:Q", title="От", format=".2f"),
            alt.Tooltip("upper:Q", title="До", format=".2f"),
            alt.Tooltip("count:Q", title="Количество"),
            alt.Tooltip("share:Q", title="Доля", format=".1%"),
        ],
    ).properties(height=320)
    st.altair_chart(hist, width="stretch")
    st.caption("Одинаковые границы интервалов и доли, а не количества, позволяют сравнивать выборки разных размеров.")

    st.subheader("Сравнение квантилей")
    qchart = alt.Chart(quantile_data(ref, cur)).mark_line(point=True).encode(
        x=alt.X("percentile:Q", title="Перцентиль", scale=alt.Scale(domain=[0, 100])),
        y=alt.Y("price:Q", title="Предсказанная цена"),
        color=color,
        tooltip=[alt.Tooltip("sample:N", title="Выборка"),
                 alt.Tooltip("percentile:Q", title="Перцентиль"),
                 alt.Tooltip("price:Q", title="Цена", format=".2f")],
    ).properties(height=300)
    st.altair_chart(qchart, width="stretch")
    st.caption("Например, P50 — медиана, P95 — цена, ниже или на уровне которой находится 95% прогнозов.")

    st.info("Сдвиг распределения прогнозов не доказывает ухудшение качества модели. "
            "Для MAE, RMSE и R² необходимы истинные цены; здесь они не используются.")
    with st.expander("Просмотр загруженных прогнозов"):
        st.write("Базовая выборка")
        st.dataframe(ref_df.head(50), width="stretch")
        st.write("Новая выборка")
        st.dataframe(cur_df.head(50), width="stretch")


if __name__ == "__main__":
    main()
