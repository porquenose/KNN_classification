import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler

# --- 1. Загрузка и кэширование данных ---
@st.cache_data
def load_data():
    df = pd.read_csv('train_data.csv')
    return df

# --- 2. Обучение модели ---
@st.cache_resource
def train_model(df):
    # Предполагаем, что последняя колонка - это 'churn'
    X = df.drop(columns=['churn'])
    y = df['churn']
    
    # Обучаем KNN (20 соседей, как в вашем примере)
    model = KNeighborsClassifier(n_neighbors=20)
    model.fit(X, y)
    
    # Сохраняем список признаков, чтобы знать, какие слайдеры создавать
    features = X.columns.tolist()
    
    # Сохраняем min и max для каждого признака, чтобы настроить ползунки
    min_vals = X.min().to_dict()
    max_vals = X.max().to_dict()
    
    return model, features, min_vals, max_vals

# --- 3. Интерфейс Streamlit ---
st.set_page_config(page_title="KNN Отток клиентов", layout="wide")
st.title('Прогнозирование оттока клиентов (KNN)')
st.write("Введите параметры клиента, чтобы предсказать, уйдет он или нет.")

# Загружаем данные и обучаем модель
df = load_data()
model, features, min_vals, max_vals = train_model(df)

# Создаем поля ввода для каждого признака
st.subheader("Параметры клиента:")
input_data = {}

# Разбиваем на колонки для красоты
cols = st.columns(2)
for i, feature in enumerate(features):
    # Берем минимальное и максимальное значение из данных
    min_v = float(min_vals[feature])
    max_v = float(max_vals[feature])
    # Среднее значение как дефолтное
    default_v = (min_v + max_v) / 2
    
    # Распределяем по колонкам
    col = cols[i % 2]
    # Используем number_input или slider. Если значения дробные, лучше number_input.
    # Для простоты используем slider, если диапазон не слишком большой.
    if max_v - min_v < 100: 
        input_data[feature] = col.slider(
            f'{feature}', 
            min_value=min_v, 
            max_value=max_v, 
            value=default_v
        )
    else:
        input_data[feature] = col.number_input(
            f'{feature}', 
            value=default_v
        )

# Кнопка для предсказания
if st.button('Предсказать отток'):
    # Преобразуем введенные данные в DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Делаем предсказание
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)[0]
    
    st.markdown("---")
    if prediction[0] == 1:
        st.error(f"**Клиент, скорее всего, УЙДЕТ.** (Вероятность: {probability[1]:.2%})")
    else:
        st.success(f"**Клиент, скорее всего, ОСТАНЕТСЯ.** (Вероятность остаться: {probability[0]:.2%})")
    
    st.write("Детальные вероятности:")
    st.write(f"Останется: {probability[0]:.4f}")
    st.write(f"Уйдет: {probability[1]:.4f}")
