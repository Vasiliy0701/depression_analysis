import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

print("🧪 ТЕСТИРУЕМ НА РЕАЛЬНЫХ ПРИМЕРАХ:")

# Загружаем модель
df = pd.read_csv('data/raw/sample_data.csv', encoding='utf-8')
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['text'])
y = df['label']

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# Реальные тестовые примеры
test_examples = [
    ("чувствую себя разбитым и уставшим от всего", 1),
    ("отлично выспался и готов к новым свершениям", 0),
    ("иногда думаю что всем было бы лучше без меня", 1),
    ("планирую отпуск и очень жду поездки", 0),
    ("проснулся с чувством тревоги и беспокойства", 1),
    ("встретил старого друга, было приятно пообщаться", 0)
]

print("\n" + "="*50)
correct = 0
for text, true_label in test_examples:
    text_vector = vectorizer.transform([text])
    prediction = model.predict(text_vector)[0]
    probability = model.predict_proba(text_vector)[0]
    
    is_correct = prediction == true_label
    if is_correct:
        correct += 1
    
    status = "✅ ВЕРНО" if is_correct else "❌ ОШИБКА"
    label_name = "Депрессия" if prediction == 1 else "Норма"
    
    print(f"{status} '{text}'")
    print(f"   Предсказано: {label_name} (вероятность: {probability[prediction]:.2%})")
    print(f"   Ожидалось: {'Депрессия' if true_label == 1 else 'Норма'}")
    print()

print(f"📊 Точность на новых примерах: {correct}/{len(test_examples)} ({correct/len(test_examples):.1%})")