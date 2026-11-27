import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import io

st.set_page_config(page_title="KNN Классификация", layout="wide")
st.title('Классификация методом KNN')
st.write("Загрузите ваш CSV-файл с данными (последняя колонка будет считаться целевой переменной).")

def load_data():
    uploaded_file = st.file_uploader("Выберите CSV файл", type="csv")
    if uploaded_file is not None:
        # Читаем файл в DataFrame
        df = pd.read_csv(uploaded_file)
        st.write("Предпросмотр загруженных данных:")
        st.dataframe(df.head())
        return df
    return None

df = load_data()

if df is not None:
    # Кнопка для запуска обучения
    if st.button('Обучить модель KNN'):
        with st.spinner('Обучение модели...'):
            try:
                # Предполагаем, что последняя колонка - это целевая переменная
                target_col = df.columns[-1]
                X = df.drop(columns=[target_col])
                y = df[target_col]
                
                # Оставляем только числовые колонки (KNN не работает с текстом без кодирования)
                X = X.select_dtypes(include=[np.number])
                
                if X.empty:
                    st.error("В данных нет числовых признаков для обучения.")
                else:
                    # Масштабирование данных (важно для KNN)
                    scaler = StandardScaler()
                    X_scaled = scaler.fit_transform(X)
                    
                    # Обучаем модель
                    model = KNeighborsClassifier(n_neighbors=5)
                    model.fit(X_scaled, y)
                    
                    # Сохраняем модель и scaler в сессию
                    st.session_state['model'] = model
                    st.session_state['scaler'] = scaler
                    st.session_state['features'] = X.columns
                    st.session_state['target_name'] = target_col
                    
                    st.success(f"Модель обучена! Предсказываем колонку: '{target_col}'")
            except Exception as e:
                st.error(f"Ошибка при обучении: {e}")

if 'model' in st.session_state:
    st.markdown("---")
    st.subheader("Введите параметры для предсказания")
    
    input_data = {}
    # Создаем поля ввода для каждого признака
    for feature in st.session_state['features']:
        # Берем среднее значение как дефолтное, чтобы пользователю было проще
        default_val = float(st.session_state.get('scaler').mean_[st.session_state['features'].get_loc(feature)])
        input_data[feature] = st.number_input(f"Значение для {feature}", value=default_val, format="%.2f")
    
    if st.button('Предсказать класс'):
        # Преобразуем введенные данные в DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Применяем то же масштабирование, что и при обучении
        input_scaled = st.session_state['scaler'].transform(input_df)
        
        # Делаем предсказание
        prediction = st.session_state['model'].predict(input_scaled)
        
        st.success(f"### Предсказанный класс: **{prediction[0]}**")
        
        # Вывод вероятностей
        st.write("Вероятности по классам:")
        probs = st.session_state['model'].predict_proba(input_scaled)[0]
        prob_df = pd.DataFrame({
            'Класс': st.session_state['model'].classes_,
            'Вероятность': probs
        })
        st.dataframe(prob_df.sort_values(by='Вероятность', ascending=False))
