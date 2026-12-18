"""
Застосунок для класифікації дефектів металевої поверхні знайденими ресурсоефективними мережами.

Запуск:  python -m streamlit run app.py
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image

from src import analysis
from src.data import load_arrays, standardize
from src.cuckoo import MAIN_ALGORITHMS
from src.experiment import load_model
from src.gradcam import grad_cam
from src.raw_data import to_gray64
from src.storage import ExperimentDB

CLASS_NAMES = {"normal": "без дефекту", "scratch": "подряпина", "crack": "тріщина", "inclusion": "включення",
               "pitting": "пітинг", "patches": "плями", "crazing": "сітка тріщин", "pitted_surface": "пітинг",
               "rolled_in_scale": "вкатана окалина", "scratches": "подряпини"}
DATASET_NAMES = {"synth": "SynthSteel-6", "neu": "NEU-CLS"}

st.set_page_config(page_title="Класифікація дефектів", layout="wide")


@st.cache_resource
def get_model(path):
    return load_model(path)


@st.cache_data
def get_eval_images(dataset):
    """Відкладена вибірка (SynthSteel-6) або тест (NEU-CLS) - дані, які не брали участі у виборі моделі."""
    h = load_arrays(dataset, "holdout")
    if h:
        return h["x_holdout"], h["y_holdout"], "відкладеної вибірки"
    a = load_arrays(dataset)
    return a["x_test"], a["y_test"], "тестової вибірки"


@st.cache_data
def list_models():
    """Моделі, вибрані за validation (по одній на метод + базові + «модель для розгортання»)."""
    db = ExperimentDB()
    last = db.query("SELECT experiment FROM fact_final ORDER BY final_id DESC LIMIT 1")
    if last.empty:
        return pd.DataFrame(), None
    experiment = last.experiment[0]
    df = db.query("""SELECT c.dataset_id AS dataset, c.method, c.model_name, c.seed, c.mean_val_bacc,
                            f.val_bacc, COALESCE(f.holdout_bacc, f.test_bacc) AS eval_bacc, f.params, f.macs,
                            f.model_path, f.confusion_json, a.arch_short, a.model_kb_int8, d.int8_file_kb
                     FROM final_choice c
                     JOIN fact_final f ON f.experiment=c.experiment AND f.model_name=c.model_name
                          AND f.dataset_id=c.dataset_id AND f.seed=c.seed
                     LEFT JOIN dim_architecture a ON a.arch_key = f.arch_key
                     LEFT JOIN fact_deploy d ON d.experiment=c.experiment AND d.method=c.method
                     WHERE c.experiment=?""", (experiment,))
    df["arch_short"] = df.arch_short.fillna(df.model_name)
    return df, experiment


models, experiment = list_models()
st.title("Класифікація дефектів металевої поверхні")
if models.empty:
    st.warning("Немає навчених моделей. Спочатку запусти `python 7_final_train.py --experiment <назва>`.")
    st.stop()

# ------------------------------------------------------------------ вибір моделі
with st.sidebar:
    st.header("Модель")
    dataset = st.radio("Навчена на", ["synth", "neu"], format_func=lambda d: DATASET_NAMES[d])
    options = models[models.dataset == dataset].reset_index(drop=True)
    # за замовчуванням - модель, вибрана правилом за validation (src/experiment.py, SELECTION_RULE)
    default = options.index[options.method == "Модель для розгортання"]
    idx = st.selectbox("Метод / модель", options.index, index=int(default[0]) if len(default) else 0,
                       format_func=lambda i: f"{options.method[i]} · {options.params[i] / 1000:.1f} тис. параметрів")
    chosen = options.loc[idx]
    st.caption(chosen.arch_short)
    c1, c2 = st.columns(2)
    c1.metric("Параметрів", f"{chosen.params:,}".replace(",", " "))
    int8 = chosen.int8_file_kb if dataset == "synth" and pd.notna(chosen.int8_file_kb) else chosen.model_kb_int8
    c2.metric("Ваги INT8", f"{int8:.1f} КБ" if pd.notna(int8) else "-")
    c1.metric("MACs", f"{chosen.macs / 1e6:.1f} млн")
    c2.metric("Val bacc", f"{chosen.val_bacc:.3f}")
    st.metric("Bacc на " + ("відкладеній вибірці" if dataset == "synth" else "тесті"), f"{chosen.eval_bacc:.3f}")
    st.caption("Модель і чекпойнт вибрано лише за validation; відкладені дані у виборі участі не брали.")

model, ckpt = get_model(chosen.model_path)
classes = ckpt["classes"]

# ------------------------------------------------------------------ класифікація
left, right = st.columns([1, 2])
with left:
    x_test, y_test, set_name = get_eval_images(dataset)
    source = st.radio("Зображення", [f"Випадкове з {set_name}", "Завантажити своє"], horizontal=True)
    true_label = None
    if source.startswith("Випадкове"):
        if st.button("Інше зображення") or "image_idx" not in st.session_state:
            st.session_state.image_idx = int(np.random.randint(len(y_test)))
        i = st.session_state.image_idx % len(y_test)
        image, true_label = x_test[i], classes[y_test[i]]
    else:
        file = st.file_uploader("PNG / JPG / BMP", type=["png", "jpg", "jpeg", "bmp"])
        if file is None:
            st.stop()
        image = to_gray64(np.asarray(Image.open(file)))
    st.image(image, width=260, caption="вхід мережі: 64×64, відтінки сірого")

x = standardize(image[None])            # та сама підготовка, що й при навчанні
probs, cam = grad_cam(model, x)
predicted = classes[int(probs.argmax())]

with right:
    st.subheader(f"Результат: {predicted} - {CLASS_NAMES.get(predicted, predicted)} ({probs.max():.0%})")
    if true_label is not None:
        if true_label == predicted:
            st.success(f"Правильно. Справжній клас: {true_label}")
        else:
            st.error(f"Помилка. Справжній клас: {true_label} - {CLASS_NAMES.get(true_label, true_label)}")
    c1, c2 = st.columns(2)
    fig = px.bar(x=probs, y=[CLASS_NAMES.get(c, c) for c in classes], orientation="h", range_x=[0, 1],
                 labels={"x": "ймовірність", "y": ""})
    fig.update_layout(height=300, margin=dict(t=10, b=10), yaxis=dict(autorange="reversed"))
    c1.plotly_chart(fig, use_container_width=True)
    fig = go.Figure([go.Heatmap(z=image[::-1], colorscale="gray", showscale=False),
                     go.Heatmap(z=cam[::-1], colorscale="Jet", opacity=0.4, showscale=False)])
    fig.update_layout(height=300, margin=dict(t=30, b=0, l=0, r=0), title="Куди «дивилась» мережа (Grad-CAM)",
                      xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"))
    c2.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ графіки
st.divider()
tab1, tab2, tab3 = st.tabs(["Точність і розмір мереж", "Матриця невідповідностей", "ICS проти інших алгоритмів"])

with tab1:
    fin = ExperimentDB().query("""
        SELECT f.dataset_id, f.model_name, AVG(COALESCE(f.holdout_bacc, f.test_bacc)) AS bacc, f.params, f.macs,
               MIN(c.method) AS method
        FROM fact_final f JOIN final_candidate c ON c.experiment=f.experiment AND c.model_name=f.model_name
        WHERE f.experiment=? AND f.dataset_id=? GROUP BY f.model_name""", (experiment, dataset))
    fig = px.scatter(fin, x="macs", y="bacc", color="method", log_x=True, hover_name="model_name",
                     hover_data={"params": True},
                     labels={"macs": "MACs (лог. шкала)", "bacc": "balanced accuracy (середнє за seed)",
                             "method": "метод"})
    fig.update_traces(marker=dict(size=11))
    fig.add_trace(go.Scatter(x=[chosen.macs], y=[chosen.eval_bacc], mode="markers", name="обрана модель",
                             marker=dict(size=18, symbol="star", color="gold", line=dict(width=1, color="black"))))
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Фіналісти кожного методу пошуку та базові моделі, повністю навчені з трьома seed.")

with tab2:
    matrix = np.array(json.loads(chosen.confusion_json), dtype=float)
    matrix = matrix / matrix.sum(1, keepdims=True)
    names = [CLASS_NAMES.get(c, c) for c in classes]
    fig = px.imshow(matrix, x=names, y=names, text_auto=".2f", color_continuous_scale="Blues",
                    labels=dict(x="передбачений клас", y="справжній клас", color="частка"))
    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Обраний чекпойнт, {'відкладена вибірка' if dataset == 'synth' else 'тест'} "
               f"{DATASET_NAMES[dataset]}.")

with tab3:
    curves = analysis.hv_curves(experiment)
    if len(curves):
        fig = go.Figure()
        for algorithm in MAIN_ALGORITHMS:
            c = curves[curves.algorithm == algorithm]
            if len(c):
                c = np.stack(c.curve.to_numpy())
                fig.add_trace(go.Scatter(x=np.arange(1, c.shape[1] + 1), y=c.mean(0), name=algorithm, mode="lines",
                                         line=dict(width=3 if algorithm == "ICS" else 2)))
        fig.update_layout(height=420, xaxis_title="кількість навчених мереж", yaxis_title="гіпероб'єм (HV)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Якість знайденого фронту Парето після кожної навченої мережі (середнє за парними повторами).")
