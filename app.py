import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# --- 1. Загрузка и кэширование данных и модели ---
@st.cache_data
def load_data():
    # Загружаем файл, который лежит рядом с app.py
    df = pd.read_csv('train_data.csv')
    return df

@st.cache_resource
def train_model(df):
    # Разделяем на признаки и цель
    X = df.drop(columns=['target'])
    y = df['target']
    
    # Обучаем KNN (k=5, можно изменить)
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X, y)
    
    # Сохраняем scaler, чтобы использовать его для новых данных
    # (В нашем случае данные в CSV уже отмасштабированы, 
    # но для новых входных данных нужно будет применить то же масштабирование)
    return model, X.columns

# Загружаем данные и обучаем модель
df = load_data()
model, feature_names = train_model(df)

# --- 2. Интерфейс Streamlit ---
st.title('Классификация методом KNN')
st.write("Введите параметры объекта для предсказания:")

# Создаем поля ввода для каждого признака
# В реальном приложении лучше знать диапазоны, но для примера используем слайдеры
input_data = {}
for feature in feature_names:
    # Берем минимальное и максимальное значение из обучающей выборки
    min_val = float(df[feature].min())
    max_val = float(df[feature].max())
    mean_val = float(df[feature].mean())
    
    # Слайдер для ввода значения
    input_data[feature] = st.slider(
        f'Признак: {feature}', 
        min_value=min_val, 
        max_value=max_val, 
        value=mean_val
    )

# Кнопка для запуска предсказания
if st.button('Предсказать класс'):
    # Преобразуем введенные данные в DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Делаем предсказание
    prediction = model.predict(input_df)
    
    st.success(f'Предсказанный класс: **{prediction[0]}**')
    
    # Вывод вероятностей (опционально)
    st.write("Вероятности по классам:")
    probs = model.predict_proba(input_df)[0]
    for class_label, prob in zip(model.classes_, probs):
        st.write(f"Класс {class_label}: {prob:.4f}")