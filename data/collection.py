import pandas as pd
import os

def create_sample_data():
    """Создаем простой демо-датасет"""
    
    # Создаем папку если не существует
    os.makedirs("data/raw", exist_ok=True)
    
    depressed_texts = [
        "сегодня снова не могу встать с кровати, всё бессмысленно",
        "почему я должен продолжать? никто не заметит, если я исчезну", 
        "чувствую себя таким одиноким, даже когда вокруг люди",
    ]
    
    normal_texts = [
        "отличный день сегодня! встретился с друзьями",
        "закончил новый проект, чувствую удовлетворение",
        "планирую поездку на выходные, уже не терпится",
    ]
    
    depressed_df = pd.DataFrame({
        "text": depressed_texts,
        "label": 1,
    })
    
    normal_df = pd.DataFrame({
        "text": normal_texts, 
        "label": 0,
    })
    
    df = pd.concat([depressed_df, normal_df], ignore_index=True)
    
    # Сохраняем с правильной кодировкой UTF-8
    df.to_csv("data/raw/sample_data.csv", index=False, encoding="utf-8")
    
    print("✅ Создан датасет с", len(df), "записями")
    print("📊 Распределение классов:")
    print(df["label"].value_counts())
    return df

if __name__ == "__main__":
    create_sample_data()