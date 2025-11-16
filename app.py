import streamlit as st
import joblib
import pandas as pd

# Загрузка модели
model_data = joblib.load('models/depression_model.pkl')
model = model_data['model']
vectorizer = model_data['vectorizer']

st.title('🔍 Анализатор текста на признаки депрессии')
st.write('Введите текст для анализа:')

text = st.text_area('Текст:')

if st.button('Проанализировать'):
    if text:
        # Предсказание
        text_vector = vectorizer.transform([text])
        prediction = model.predict(text_vector)[0]
        probability = model.predict_proba(text_vector)[0]
        
        if prediction == 1:
            st.error(f'🔴 Обнаружены признаки депрессии (вероятность: {probability[1]:.1%})')
            st.info('💡 Рекомендуется обратиться к специалисту')
        else:
            st.success(f'🟢 Текст в норме (вероятность: {probability[0]:.1%})')
            st.info('💡 Продолжайте следить за своим эмоциональным состоянием')
    else:
        st.warning('Введите текст для анализа')

st.markdown('---')
st.markdown('**⚠️ Важно:** Это исследовательский проект и не заменяет профессиональную диагностику.')
