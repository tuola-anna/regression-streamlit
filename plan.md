# План разработки MLOps приложения — прогнозирования цен на жильё

## Этап 1. Структура проекта

```
Streamlit/
├── app.py                  # Основной Streamlit-интерфейс
├── model/
│   └── train.py            # Скрипт обучения модели
├── data/                   # Датасет
│   └── data.csv
├── models/                 # Сохранённые модели (joblib)
├── requirements.txt        # Зависимости
├── .ruff.toml              # Конфигурация ruff
├── .streamlit/
│   └── config.toml         # Конфигурация Streamlit
└── plan.md                 # Этот файл
```

## Этап 2. Обучение модели (`model/train.py`) ✅

- Загрузка датасета из `data/data.csv`
- Целевая переменная: `Price` (переименовать в `price`)
- Предобработка данных (обработка пропусков, кодирование категориальных признаков)
- Разделение на train/test
- Обучение модели (GradientBoosting)
- Оценка метриками (MAE, RMSE, R²)
- Сохранение модели и preprocessing pipeline в `models/` через `joblib`
- **R²: 0.8184, MAE: 10.1M, RMSE: 34.7M**

## Этап 3. Streamlit-приложение (`app.py`) ✅

- Загрузка готовой модели и pipeline из `models/` при старте
- Признаки датасета: `Apartment type`, `Metro station`, `Minutes to metro`, `Region`, `Number of rooms`, `Area`, `Living area`, `Kitchen area`, `Floor`, `Number of floors`, `Renovation`
- Форма ввода признаков через Streamlit-виджеты (`st.number_input`, `st.selectbox`, `st.multiselect` и т.д.)
- Отображение предсказанной цены через `st.metric`
- Кэширование модели через `@st.cache_resource` (модель — ресурс, не данные)
- Без переобучения на лету — модель только предсказывает
- Сайдбар с параметрами, проверка заполнения, отображение деталей

## Этап 4. Линтинг и форматирование ✅

- Настройка `ruff` через `.ruff.toml`
- Проверка: `ruff check .` и `ruff format --check .`
- Все проверки пройдены

## Этап 5. CI/CD (`.github/workflows/ci.yml`) ✅

- Проверка линтинга: `ruff check .` и `ruff format --check .`
- Проверка синтаксиса: `python -m py_compile` для всех `.py` файлов
- Установка зависимостей из `requirements.txt`
- Запуск приложения в headless-режиме для проверки старта: `streamlit run app.py --server.headless=true`
- Триггер: push и pull request на ветку `main`
- Использовать Python 3.11+

## Этап 6. Зависимости (`requirements.txt`)

- `streamlit`
- `joblib`
- `scikit-learn`
- `pandas`
- `numpy`
- `ruff`

## Ограничения

- Только Streamlit-виджеты (без HTML/CSS/JS, без Django/Flask/Gradio)
- Модель загружается из `joblib`, не встраивается в код
- Модель не переобучается при перерисовке
- Модель кэшируется через `@st.cache_data`
