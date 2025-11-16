import pandas as pd
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

def train_and_save_model():
    """Обучает и сохраняет модель"""
    
    # Создаем папку models если нет
    os.makedirs("models", exist_ok=True)
    
    # Загрузка данных
    df = pd.read_csv("data/raw/sample_data.csv", encoding="utf-8")
    
    # Подготовка features
    vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df['text'])
    y = df['label']
    
    # Обучение модели
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Сохранение модели и векторайзера
    model_data = {
        'model': model,
        'vectorizer': vectorizer,
        'classes': ['Норма', 'Депрессия']
    }
    
    joblib.dump(model_data, "models/depression_model.pkl")
    print("✅ Модель сохранена в models/depression_model.pkl")

if __name__ == "__main__":
    train_and_save_model()