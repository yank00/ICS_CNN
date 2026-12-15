"""
Застосунок для класифікації дефектів металевої поверхні знайденими ресурсоефективними мережами.

Запуск:  python -m streamlit run app.py
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image

from src import analysis
from src.data import load_arrays, standardize
from src.experiment import MODELS_DIR, load_model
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
def get_test_images(dataset):
    a = load_arrays(dataset)
    return a["x_test"], a["y_test"]


@st.cache_data
def list_models():
    """Таблиця збережених моделей (по одній на архітектуру і датасет - з найкращим seed)."""
    rows = []
    for path in glob.glob(os.path.join(MODELS_DIR, "*.pt")):
        run_id, key, dataset, seed = re.match(r"run(\d+)_(\w+)_(synth|neu)_s(\d+)\.pt", os.path.basename(path)).groups()
        _, ckpt = get_model(path)
        rows.append({"path": path, "run_id": int(run_id), "arch_key": key, "dataset": dataset, "seed": int(seed),
                     "test_bacc": ckpt["test"]["bacc"], "arch": ckpt["arch"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("test_bacc", ascending=False).drop_duplicates(["arch_key", "dataset"])
    res = ExperimentDB().query("SELECT arch_key, arch_short, params, macs, model_kb_int8 FROM dim_architecture")
    return df.merge(res, on="arch_key").sort_values(["dataset", "macs"])


models = list_models()
st.title("Класифікація дефектів металевої поверхні")
if models.empty:
    st.warning("Немає навчених моделей. Спочатку запусти `python 7_final_train.py --run <номер> --dataset synth`.")
    st.stop()

# ------------------------------------------------------------------ вибір моделі
with st.sidebar:
    st.header("Модель")
    dataset = st.radio("Навчена на", ["synth", "neu"], format_func=lambda d: DATASET_NAMES[d])
    options = models[models.dataset == dataset].reset_index(drop=True)
    # за замовчуванням - найменша мережа, точність якої не більше ніж на 0.01 нижча за найкращу
    default = int(options[options.test_bacc >= options.test_bacc.max() - 0.01].macs.idxmin())
    idx = st.selectbox("Архітектура", options.index, index=default,
                       format_func=lambda i: f"{options.params[i] / 1000:.1f} тис. параметрів · "
                                             f"bacc {options.test_bacc[i]:.3f}")
    chosen = options.loc[idx]
    st.caption(chosen.arch_short)
    c1, c2 = st.columns(2)
    c1.metric("Параметрів", f"{chosen.params:,}".replace(",", " "))
    c2.metric("Розмір (int8)", f"{chosen.model_kb_int8:.1f} КБ")
    c1.metric("MACs", f"{chosen.macs / 1e6:.1f} млн")
    c2.metric("Test bacc", f"{chosen.test_bacc:.3f}")

model, ckpt = get_model(chosen.path)
classes = ckpt["classes"]

# ------------------------------------------------------------------ класифікація
left, right = st.columns([1, 2])
with left:
    source = st.radio("Зображення", ["Випадкове з тестової вибірки", "Завантажити своє"], horizontal=True)
    true_label = None
    if source.startswith("Випадкове"):
        x_test, y_test = get_test_images(dataset)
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
    final = analysis.final_results(int(chosen.run_id))
    final["Датасет"] = final.dataset_id.map(DATASET_NAMES)
    fig = px.line(final, x="macs", y="test_bacc", color="Датасет", markers=True, log_x=True,
                  hover_name="arch_short", hover_data={"params": True},
                  labels={"macs": "MACs (лог. шкала)", "test_bacc": "balanced accuracy на тесті"})
    fig.add_trace(go.Scatter(x=[chosen.macs], y=[chosen.test_bacc], mode="markers", name="обрана модель",
                             marker=dict(size=16, symbol="star", color="gold", line=dict(width=1, color="black"))))
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Мережі з фронту Парето, знайденого ICS: чим більша мережа, тим точніша, але точність насичується.")

with tab2:
    cm = ExperimentDB().query("SELECT confusion_json FROM fact_final WHERE run_id=? AND arch_key=? AND dataset_id=?",
                              (int(chosen.run_id), chosen.arch_key, dataset))
    matrix = np.sum([np.array(json.loads(m)) for m in cm.confusion_json], axis=0)
    matrix = matrix / matrix.sum(1, keepdims=True)
    names = [CLASS_NAMES.get(c, c) for c in classes]
    fig = px.imshow(matrix, x=names, y=names, text_auto=".2f", color_continuous_scale="Blues",
                    labels=dict(x="передбачений клас", y="справжній клас", color="частка"))
    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Тестова вибірка {DATASET_NAMES[dataset]}, сума по {len(cm)} запусках з різними seed.")

with tab3:
    runs = analysis.runs()
    experiments = runs.dropna(subset=["experiment"]).groupby("experiment").size()
    if len(experiments):
        conv = analysis.convergence(experiments.idxmax())     # експеримент з найбільшою кількістю запусків
        grid = np.linspace(conv.groupby("run_id").n_trained.min().max(), conv.n_trained.max(), 60)
        fig = go.Figure()
        for algorithm, group in conv.groupby("algorithm"):
            curves = np.array([np.interp(grid, g.n_trained, g.hv) for _, g in group.groupby("run_id")])
            fig.add_trace(go.Scatter(x=grid, y=curves.mean(0), name=algorithm, mode="lines", line=dict(width=3)))
        fig.update_layout(height=420, xaxis_title="кількість навчених мереж", yaxis_title="гіпероб'єм (HV)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Якість знайденого фронту Парето залежно від кількості навчених мереж (середнє по запусках).")
