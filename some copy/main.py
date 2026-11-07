from some.sematic_matcher import SemanticRelationExtractor, style_text
import pandas as pd

# --- ТЕСТОВЫЙ ЗАПУСК (ДЕМО ДЛЯ НИР) ---
if __name__ == "__main__":
    # Тестовый датасет: имитируем три разные таблицы в мультимодальной экосистеме
    # Обрати внимание: имена полей разные (user_id vs client_code), но описания семантически близки!
    mock_schema_data = [
        # Таблица Users
        {"table_name": "users", "field_name": "id", "description": "Unique identifier for the registered user account."},
        {"table_name": "users", "field_name": "created_at", "description": "The timestamp when the profile was created."},
        
        # Таблица Orders (Реляционная или Документная)
        {"table_name": "orders", "field_name": "order_id", "description": "Primary key of the purchase order."},
        {"table_name": "orders", "field_name": "client_code", "description": "The unique ID of the customer who made this transaction."},
        {"table_name": "orders", "field_name": "registered_date", "description": "The date and time when the order was placed."},
        
        # Таблица Logs (Ключ-значение или Граф)
        {"table_name": "system_logs", "field_name": "account_ref", "description": "Reference number of the user log event."},
        {"table_name": "system_logs", "field_name": "event_time", "description": "Exact timestamp of the system activity."}
    ]
    
    df_schema = pd.DataFrame(mock_schema_data)
    
    # Запуск экстрактора
    extractor = SemanticRelationExtractor()
    
    # Извлекаем связи с порогом 0.55 (оптимально для MiniLM на очищенном тексте)
    detected_relations = extractor.extract_relations(df_schema, threshold=0.55)
    
    # Вывод результатов
    print(style_text("\n[ОБНАРУЖЕННЫЕ СЕМАНТИЧЕСКИЕ ОТНОШЕНИЯ]:", "green"))
    if detected_relations.empty:
        print("Связей не обнаружено. Попробуйте снизить порог (threshold).")
    else:
        for idx, row in detected_relations.iterrows():
            print(f"\nСвязь #{idx+1} (Уверенность: {row['Semantic Score']})")
            print(f"  {row['Source Table']}.{row['Source Field']} <---> {row['Target Table']}.{row['Target Field']}")
            print(f"  Описания: '{row['Source Desc']}' || '{row['Target Desc']}'")