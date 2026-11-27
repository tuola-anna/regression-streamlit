"""Streamlit-приложение для прогнозирования цен на жильё."""

import os

import joblib
import pandas as pd
import streamlit as st

# ── Настройки страницы ───────────────────────────────────────────────
st.set_page_config(page_title="Прогноз цен на жильё", layout="wide")

# ── Загрузка модели (кэширование) ────────────────────────────────────
MODEL_PATH = os.path.join("models", "house_price_model.joblib")


@st.cache_resource
def load_model():
    """Загрузка обученной модели из joblib."""
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Модель не найдена: {MODEL_PATH}. Сначала обучите модель через model/train.py"
        )
        return None
    return joblib.load(MODEL_PATH)


model = load_model()

if model is None:
    st.stop()

# ── Сайдбар — параметры ─────────────────────────────────────────────
with st.sidebar:
    st.header("Параметры жилья")

    apartment_type = st.selectbox(
        "Тип жилья",
        options=["Secondary", "New building"],
        index=None,
        placeholder="Выберите...",
        label_visibility="collapsed",
    )

    region = st.selectbox(
        "Регион",
        options=["Moscow region", "Moscow"],
        index=None,
        placeholder="Выберите...",
        label_visibility="collapsed",
    )

    # ── Метро: текстовый ввод с подсказкой (547 станций) ─────────────
    metro_station = st.text_input(
        "Метро",
        placeholder="Название станции",
        label_visibility="collapsed",
    )

    minutes_to_metro = st.number_input(
        "Минут до метро",
        min_value=0.0,
        max_value=120.0,
        value=10.0,
        step=1.0,
        label_visibility="collapsed",
    )

    number_of_rooms = st.selectbox(
        "Кол-во комнат",
        options=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12],
        index=None,
        placeholder="Выберите...",
        label_visibility="collapsed",
    )

    area = st.number_input(
        "Общая площадь (м²)",
        min_value=0.0,
        max_value=500.0,
        value=40.0,
        step=1.0,
        label_visibility="collapsed",
    )

    living_area = st.number_input(
        "Жилая площадь (м²)",
        min_value=0.0,
        max_value=400.0,
        value=20.0,
        step=1.0,
        label_visibility="collapsed",
    )

    kitchen_area = st.number_input(
        "Кухня (м²)",
        min_value=0.0,
        max_value=50.0,
        value=10.0,
        step=1.0,
        label_visibility="collapsed",
    )

    floor = st.number_input(
        "Этаж",
        min_value=1,
        max_value=100,
        value=5,
        step=1,
        label_visibility="collapsed",
    )

    number_of_floors = st.number_input(
        "Этажей в доме",
        min_value=1,
        max_value=100,
        value=10,
        step=1,
        label_visibility="collapsed",
    )

    renovation = st.selectbox(
        "Ремонт",
        options=[
            "Cosmetic",
            "European-style renovation",
            "Without renovation",
            "Designer",
        ],
        index=None,
        placeholder="Выберите...",
        label_visibility="collapsed",
    )

# ── Заголовок ────────────────────────────────────────────────────────
st.title("Прогноз цены на жильё")
st.caption("Введите параметры жилья в боковой панели и нажмите кнопку")

# ── Кнопка прогноза ──────────────────────────────────────────────────
if st.button("Рассчитать стоимость", use_container_width=True):
    # Проверка заполнения
    required = {
        "Тип жилья": apartment_type,
        "Регион": region,
        "Метро": metro_station,
        "Кол-во комнат": number_of_rooms,
        "Ремонт": renovation,
    }
    missing = [k for k, v in required.items() if v is None or v == ""]

    if missing:
        st.error(f"Заполните обязательные поля: {', '.join(missing)}")
        st.stop()

    # Формирование DataFrame для предсказания
    input_df = pd.DataFrame(
        {
            "Apartment type": [apartment_type],
            "Metro station": [metro_station],
            "Minutes to metro": [minutes_to_metro],
            "Region": [region],
            "Number of rooms": [number_of_rooms],
            "Area": [area],
            "Living area": [living_area],
            "Kitchen area": [kitchen_area],
            "Floor": [floor],
            "Number of floors": [number_of_floors],
            "Renovation": [renovation],
        }
    )

    # Предсказание
    prediction = model.predict(input_df)[0]

    # Отображение результата
    st.metric(
        label="Прогнозируемая стоимость",
        value=f"{prediction:,.0f} ₽",
        delta=None,
    )

    # Детали
    st.markdown("---")
    st.subheader("Введённые параметры")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Общая площадь", f"{area:.1f} м²")
        st.metric("Жилая площадь", f"{living_area:.1f} м²")
        st.metric("Кухня", f"{kitchen_area:.1f} м²")
    with col2:
        st.metric("Комнат", number_of_rooms)
        st.metric("Этаж", f"{floor} из {number_of_floors}")
        st.metric("Минут до метро", f"{minutes_to_metro:.0f}")
    with col3:
        st.metric("Тип жилья", apartment_type)
        st.metric("Регион", region)
        st.metric("Ремонт", renovation)
    st.metric("Метро", metro_station)
