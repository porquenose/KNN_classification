import io
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

st.title('Классификация оттока клиентов (KNN)')
def load_files():
    train_file = st.file_uploader(
        label='Выберите обучающий файл',
        type=["xlsx", "csv"],
        key="train"
    )
    test_file = st.file_uploader(
        label='Выберите рабочий файл',
        type=["xlsx", "csv"],
        key="test"
    )
    
    if train_file is not None and test_file is not None:
        if train_file.name.endswith('.csv'):
            df_train = pd.read_csv(train_file)
        else:
            df_train = pd.read_excel(train_file)
            
        if test_file.name.endswith('.csv'):
            df_test = pd.read_csv(test_file)
        else:
            df_test = pd.read_excel(test_file)
            
        return df_train, df_test
    else:
        return None, None

def preprocess_data(df):
    df = df.copy()
    df.drop_duplicates(inplace=True)
    df = df[[c for c in df.columns if len(df[c].unique()) > 1]]
    
    df_num = df.select_dtypes(include=[np.number])
    df_cat = df.select_dtypes(exclude=[np.number])
    
    def encode_and_bind(original_dataframe, feature):
        dummies = pd.get_dummies(original_dataframe[feature])
        res = pd.concat([original_dataframe, dummies], axis=1)
        res = res.drop([feature], axis=1)
        return res
    
    for feature in list(df_cat.columns):
        df_cat = encode_and_bind(df_cat, feature)
    
    new_df = pd.concat([df_num, df_cat], axis=1)
    new_df.dropna(axis=0, inplace=True)
    return new_df

def train_and_predict(df_train, df_test):
    new_df = preprocess_data(df_train)
    all_columns = list(new_df.columns)
    churn_idx = all_columns.index('churn')
    scaler = MinMaxScaler()
    new_df_values = scaler.fit_transform(new_df)
    new_df_values = np.nan_to_num(new_df_values, copy=True, nan=0.0)
    X = np.delete(new_df_values, churn_idx, axis=1)
    Y = new_df_values[:, churn_idx]
    x_train, x_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )
        # Обучение KNN
    model_knn = KNeighborsClassifier(5)
    model_knn.fit(x_train, y_train)
    pred_res = model_knn.predict(x_test)
    knn_accuracy = accuracy_score(y_test, pred_res)
    
    df_new = df_test.copy()
    df_new.drop_duplicates(inplace=True)
    df_new = df_new[[c for c in df_new.columns if len(df_new[c].unique()) > 1]]
    
    df_num_new = df_new.select_dtypes(include=[np.number])
    df_cat_new = df_new.select_dtypes(exclude=[np.number])
    
    def encode_and_bind(original_dataframe, feature):
        dummies = pd.get_dummies(original_dataframe[feature])
        res = pd.concat([original_dataframe, dummies], axis=1)
        res = res.drop([feature], axis=1)
        return res
    
    for feature in list(df_cat_new.columns):
        df_cat_new = encode_and_bind(df_cat_new, feature)
    
    new_data_df = pd.concat([df_num_new, df_cat_new], axis=1)
    
    for col in all_columns:
        if col not in new_data_df.columns:
            new_data_df[col] = 0
    new_data_df = new_data_df[all_columns]
    
    new_data = new_data_df.values
    new_data = np.nan_to_num(new_data, copy=True, nan=0.0)
    new_data = scaler.transform(new_data)
    
    new_data = np.delete(new_data, churn_idx, axis=1)

    pred_new = model_knn.predict(new_data)
    n_churn = int(np.sum(pred_new == 1))
    
    return knn_accuracy, n_churn, len(pred_new), pred_new

df_train, df_test = load_files()
result = st.button('Распознать')

if result:
    if df_train is not None and df_test is not None:
        with st.spinner('Обработка...'):
            try:
                acc, n_churn, total, predictions = train_and_predict(df_train, df_test)

                st.write('Результаты распознавания:')
                st.write(f'Точность классификации: {acc:.4f}')
                st.write(f'Клиентов, которые покинут банк: {n_churn}')
                # Вывод предсказаний для первых 10
                st.write('Предсказания для первых 10 клиентов:')
                for i in range(min(10, len(predictions))):
                    st.write(f'Клиент {i+1}: {predictions[i]}')
            except Exception as e:
                st.error(f"Ошибка: {e}")
    else:
        st.warning("Загрузите оба файла!")
