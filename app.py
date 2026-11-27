import io
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- 1. Загрузка файлов (как в примере) ---
def load_train_data():
    """Загрузка обучающего файла (с колонкой churn)"""
    st.sidebar.header("1. Обучающие данные")
    uploaded_file = st.sidebar.file_uploader(
        label='Выберите обучающий файл (с колонкой churn)', 
        type=["csv", "xlsx"]
    )
    if uploaded_file is not None:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        return df
    return None

def load_test_data():
    """Загрузка файла для предсказания (без колонки churn)"""
    st.sidebar.header("2. Данные для предсказания")
    uploaded_file = st.sidebar.file_uploader(
        label='Выберите файл для предсказания (без churn)', 
        type=["csv", "xlsx"]
    )
    if uploaded_file is not None:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        return df
    return None

# --- 2. Препроцессинг и обучение (из вашей ЛБ1) ---
@st.cache_resource
def train_knn(df_train):
    # Предобработка (как в вашей ЛБ1)
    df = df_train.copy()
    df.drop_duplicates(inplace=True)
    df = df[[c for c in df.columns if len(df[c].unique()) > 1]]
    
    target_col = 'churn'
    if target_col not in df.columns:
        st.error("В обучающем файле нет колонки 'churn'.")
        return None, None, None
    
    # One-Hot Encoding
    df_num = df.select_dtypes(include=[np.number])
    df_cat = df.select_dtypes(exclude=[np.number])
    
    def encode_and_bind(original_dataframe, feature):
        dummies = pd.get_dummies(original_dataframe[feature])
        res = pd.concat([original_dataframe, dummies], axis=1)
        res = res.drop([feature], axis=1)
        return res
    
    for feature in list(df_cat.columns):
        if feature == target_col: continue
        df_cat = encode_and_bind(df_cat, feature)
    
    new_df = pd.concat([df_num, df_cat], axis=1)
    new_df.dropna(axis=0, inplace=True)
    
    # Нормализация
    scaler = MinMaxScaler()
    X_cols = [c for c in new_df.columns if c != target_col]
    new_df[X_cols] = scaler.fit_transform(new_df[X_cols])
    
    X = new_df.drop(columns=[target_col])
    y = new_df[target_col]
    
    # Обучение
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = KNeighborsClassifier(n_neighbors=20)
    model.fit(x_train, y_train)
    
    acc = accuracy_score(y_test, model.predict(x_test))
    return model, scaler, X_cols, acc

# --- 3. Основной интерфейс ---
st.title('Классификация оттока клиентов (KNN)')

# Загружаем обучающие данные
df_train = load_train_data()

# Кнопка "Обучить модель" (появляется, если загружен обучающий файл)
if df_train is not None:
    st.sidebar.success("Обучающий файл загружен!")
    if st.sidebar.button('Обучить модель'):
        with st.spinner('Обучение KNN...'):
            model, scaler, feature_cols, acc = train_knn(df_train)
            if model is not None:
                st.session_state['model'] = model
                st.session_state['scaler'] = scaler
                st.session_state['features'] = feature_cols
                st.sidebar.success(f"Модель обучена! Точность: {acc:.2%}")

# Блок предсказания (появляется, если модель обучена и загружен файл для предсказания)
if 'model' in st.session_state:
    df_test = load_test_data()
    
    if df_test is not None:
        st.write("### Предпросмотр данных для предсказания:")
        st.dataframe(df_test.head())
        
        if st.button('Распознать (Предсказать отток)'):
            with st.spinner('Предсказание...'):
                try:
                    # Копируем данные для предсказания
                    df_pred = df_test.copy()
                    
                    # Удаляем churn, если он случайно есть
                    if 'churn' in df_pred.columns:
                        df_pred = df_pred.drop(columns=['churn'])
                    
                    # Применяем ту же предобработку (One-Hot)
                    df_num = df_pred.select_dtypes(include=[np.number])
                    df_cat = df_pred.select_dtypes(exclude=[np.number])
                    
                    def encode_and_bind(original_dataframe, feature):
                        dummies = pd.get_dummies(original_dataframe[feature])
                        res = pd.concat([original_dataframe, dummies], axis=1)
                        res = res.drop([feature], axis=1)
                        return res
                    
                    for feature in list(df_cat.columns):
                        df_cat = encode_and_bind(df_cat, feature)
                    
                    new_df_pred = pd.concat([df_num, df_cat], axis=1)
                    
                    # Приводим колонки к тем, что были при обучении
                    for col in st.session_state['features']:
                        if col not in new_df_pred.columns:
                            new_df_pred[col] = 0
                    new_df_pred = new_df_pred[st.session_state['features']]
                    
                    # Нормализация тем же scaler'ом
                    new_df_pred = st.session_state['scaler'].transform(new_df_pred)
                    
                    # Предсказание
                    predictions = st.session_state['model'].predict(new_df_pred)
                    
                    # Вывод результатов
                    st.write('**Результаты предсказания:**')
                    result_df = df_test.copy()
                    result_df['predicted_churn'] = predictions
                    st.dataframe(result_df)
                    
                    n_churn = int(np.sum(predictions == 1))
                    st.success(f"Клиентов, которые покинут банк: **{n_churn}** из **{len(predictions)}**")
                    
                except Exception as e:
                    st.error(f"Ошибка при предсказании: {e}")
