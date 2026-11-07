import pandas as pd
import numpy as np
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class SemanticRelationExtractor:
    def __init__(self, embedding_model_name='all-MiniLM-L6-v2'):
        """
        Инициализация пайплайна.
        all-MiniLM-L6-v2 — супер-быстрая и точная модель для поиска семантического сходства.
        en_core_web_sm — легковесная NLP модель от spaCy для разбора текста.
        """
        print("Загрузка NLP моделей...")
        self.nlp = spacy.load("en_core_web_sm")
        self.embedder = SentenceTransformer(embedding_model_name)
        print("Модели успешно загружены!")

    def _preprocess_description(self, text: str) -> str:
        """
        NLP-предобработка: лемматизация, удаление стоп-слов и пунктуации.
        Помогает очистить шум в описаниях полей.
        """
        if not isinstance(text, str) or text.strip() == "":
            return ""
        
        doc = self.nlp(text.lower())
        # Выделяем значащие слова (существительные, глаголы, прилагательные), убирая мусор
        clean_tokens = [
            token.lemma_ for token in doc 
            if not token.is_stop and not token.is_punct and token.pos_ in ['NOUN', 'PROPN', 'VERB', 'ADJ']
        ]
        return " ".join(clean_tokens)

    def extract_relations(self, df: pd.DataFrame, threshold: float = 0.55) -> pd.DataFrame:
        """
        Основной алгоритм: расчет эмбеддингов и извлечение связей по пороговому значению.
        """
        print(style_text("\n[Запуск алгоритма извлечения семантических связей]", "bold"))
        
        # 1. Предобработка описаний
        print("Шаг 1: Очистка и лемматизация текстовых описаний...")
        df['processed_desc'] = df['description'].apply(self._preprocess_description)
        
        # Нам нужны только поля, у которых есть хоть какое-то описание
        valid_df = df[df['processed_desc'] != ""].reset_index(drop=True)
        
        if len(valid_df) < 2:
            print("Недостаточно данных с валидными описаниями для поиска связей.")
            return pd.DataFrame()

        # 2. Генерация эмбеддингов
        print("Шаг 2: Векторизация описаний (генерация семантических эмбеддингов)...")
        embeddings = self.embedder.encode(valid_df['processed_desc'].tolist(), show_progress_bar=False)

        # 3. Вычисление косинусного сходства (матрица N x N)
        print("Шаг 3: Расчет матрицы косинусного сходства...")
        sim_matrix = cosine_similarity(embeddings)

        # 4. Фильтрация и формирование графа отношений
        print(f"Шаг 4: Поиск скрытых связей (порог сходства >= {threshold})...")
        relations = []
        num_fields = len(valid_df)

        for i in range(num_fields):
            for j in range(i + 1, num_fields):
                # Исключаем связи внутри одной и той же таблицы
                if valid_df.iloc[i]['table_name'] == valid_df.iloc[j]['table_name']:
                    continue
                
                score = sim_matrix[i][j]
                if score >= threshold:
                    relations.append({
                        "Source Table": valid_df.iloc[i]['table_name'],
                        "Source Field": valid_df.iloc[i]['field_name'],
                        "Target Table": valid_df.iloc[j]['table_name'],
                        "Target Field": valid_df.iloc[j]['field_name'],
                        "Semantic Score": round(float(score), 4),
                        "Source Desc": valid_df.iloc[i]['description'],
                        "Target Desc": valid_df.iloc[j]['description']
                    })

        result_df = pd.DataFrame(relations)
        if not result_df.empty:
            # Сортируем по убыванию уверенности алгоритма
            result_df = result_df.sort_values(by="Semantic Score", ascending=False).reset_index(drop=True)
        
        return result_df

# Вспомогательная функция для красивого вывода в консоль
def style_text(text, style="normal"):
    if style == "bold": return f"\033[1m{text}\033[0m"
    if style == "green": return f"\033[92m{text}\033[0m"
    return text


