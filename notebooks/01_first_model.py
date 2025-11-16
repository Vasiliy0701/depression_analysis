import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 50)
print("🚀 ЗАПУСК ПРОЕКТА: Анализ депрессии по текстам")
print("=" * 50)

print("\n📥 Загружаем данные...")
df = pd.read_csv("data/raw/sample_data.csv", encoding="utf-8")
print(f"✅ Данные загружены! Размер: {df.shape}")

print("\n📊 Анализ данных:")
print(f"• Всего записей: {len(df)}")
print(f"• Депрессивных текстов: {sum(df['label'] == 1)}")
print(f"• Нормальных текстов: {sum(df['label'] == 0)}")

print("\n📝 Примеры текстов:")
print("\n🔴 Тексты с признаками депрессии:")
for text in df[df['label'] == 1]['text'].head():
    print(f"   - {text}")

print("\n🟢 Нормальные тексты:")
for text in df[df['label'] == 0]['text'].head():
    print(f"   - {text}")

print("\n🤖 Создаем features...")
vectorizer = TfidfVectorizer(
    analyzer='word',
    ngram_range=(1, 2),  # Учитываем отдельные слова и пары слов
    max_features=1000
)
X = vectorizer.fit_transform(df['text'])
y = df['label']

print(f"✅ Создано {X.shape[1]} features")

print("\n🎯 Обучаем модель Random Forest...")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    max_depth=10
)
model.fit(X, y)

# Предсказания
predictions = model.predict(X)
prediction_proba = model.predict_proba(X)

print("\n📈 РЕЗУЛЬТАТЫ МОДЕЛИ:")
print(classification_report(y, predictions, target_names=['Норма', 'Депрессия']))

print("\n🔮 ТЕСТИРУЕМ МОДЕЛЬ:")
test_cases = [
    "сегодня всё плохо и грустно, не хочу ничего делать",
    "отлично провел время с друзьями, было весело",
    "не вижу смысла жить дальше, всё безнадежно",
    "планирую новые проекты и путешествия",
    "чувствую пустоту внутри и одиночество",
    "получил повышение на работе, очень рад"
]

print("\n" + "=" * 40)
for i, text in enumerate(test_cases, 1):
    text_vector = vectorizer.transform([text])
    prediction = model.predict(text_vector)[0]
    probability = model.predict_proba(text_vector)[0]
    
    depression_prob = probability[1]  # Вероятность депрессии
    normal_prob = probability[0]      # Вероятность нормы
    
    if prediction == 1:
        result = "🔴 ДЕПРЕССИЯ"
        confidence = depression_prob
    else:
        result = "🟢 НОРМА"
        confidence = normal_prob
        
    print(f"{i}. '{text}'")
    print(f"   → {result} (уверенность: {confidence:.2%})")
    print()

print("=" * 50)
print("✅ ПРОЕКТ УСПЕШНО ЗАПУЩЕН!")
print("💡 Модель готова к использованию!")
print("🎯 Следующие шаги: расширение датасета, добавление новых features")
print("=" * 50)