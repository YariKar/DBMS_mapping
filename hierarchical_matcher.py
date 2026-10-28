import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from hungarian_matcher import HungarianMatcher

class HierarchicalSchemaMatcher:
    """
    Иерархический двухэтапный сопоставитель схем (НИР3):
    Этап 1: Выравнивание таблиц/контейнеров (Table-Level 1-to-1 Hungarian Matching).
    Этап 2: Локальное 1-to-1 сопоставление колонок внутри каждой сопоставленной пары таблиц с помощью Венгерского алгоритма.
    """
    def __init__(self, hybrid_matcher, table_threshold=0.10, top_k_tables=1, min_table_similarity=None, min_column_similarity=None, **kwargs):
        self.hybrid_matcher = hybrid_matcher
        
        # Поддержка любого стиля вызова конструктора для 100% совместимости
        if min_table_similarity is not None:
            self.table_threshold = min_table_similarity
        else:
            self.table_threshold = table_threshold
            
        self.top_k_tables = top_k_tables
        
        col_thresh = min_column_similarity if min_column_similarity is not None else 0.20
        self.hungarian_matcher = HungarianMatcher(min_similarity_threshold=col_thresh)

    def _build_table_descriptions(self, df):
        """ Сбор агрегированного описания для каждой таблицы """
        table_records = []
        grouped = df.groupby(['system', 'container'])
        for (sys_name, container_name), group in grouped:
            col_names = " ".join(group['element'].astype(str).tolist())
            col_descs = " ".join(group['description'].fillna('').astype(str).tolist())
            aggregated_text = f"{container_name} {col_names} {col_descs}"
            cleaned_text = self.hybrid_matcher._clean(aggregated_text)
            table_records.append({
                'system': sys_name,
                'container': container_name,
                'clean_text': cleaned_text,
                'columns_df': group.copy()
            })
        return table_records

    def find_matches(self, df, column_threshold=0.30):
        # 1. Агрегируем описание на уровне таблиц
        table_records = self._build_table_descriptions(df)
        
        systems = list(set([r['system'] for r in table_records]))
        if len(systems) < 2:
            return pd.DataFrame(columns=["A_Sys", "A_Loc", "B_Sys", "B_Loc", "Base_Score", "Score", "Boosts", "A_Desc", "B_Desc"])

        # Разделяем таблицы по системам (например, MIMIC vs OMOP_CDM)
        sys_a = systems[0]
        tables_a = [r for r in table_records if r['system'] == sys_a]
        tables_b = [r for r in table_records if r['system'] != sys_a]

        if not tables_a or not tables_b:
            return pd.DataFrame(columns=["A_Sys", "A_Loc", "B_Sys", "B_Loc", "Base_Score", "Score", "Boosts", "A_Desc", "B_Desc"])

        # 2. Векторизуем тексты таблиц для Table-Level alignment
        texts_a = [r['clean_text'] for r in tables_a]
        texts_b = [r['clean_text'] for r in tables_b]

        embedder = self.hybrid_matcher.embedder
        vecs_a = embedder.encode(texts_a, show_progress_bar=False)
        vecs_b = embedder.encode(texts_b, show_progress_bar=False)

        tbl_sim_matrix = cosine_similarity(vecs_a, vecs_b)

        # 3. Находим кандидаты пар таблиц
        table_pairs_raw = []
        for i, tbl_a in enumerate(tables_a):
            for j, tbl_b in enumerate(tables_b):
                score = tbl_sim_matrix[i, j]
                if score >= self.table_threshold:
                    table_pairs_raw.append({
                        'A_Sys': tbl_a['system'],
                        'A_Loc': tbl_a['container'],
                        'B_Sys': tbl_b['system'],
                        'B_Loc': tbl_b['container'],
                        'Score': score,
                        'tbl_a_obj': tbl_a,
                        'tbl_b_obj': tbl_b
                    })

        if not table_pairs_raw:
            return pd.DataFrame(columns=["A_Sys", "A_Loc", "B_Sys", "B_Loc", "Base_Score", "Score", "Boosts", "A_Desc", "B_Desc"])

        df_tbl_raw = pd.DataFrame(table_pairs_raw)
        
        # Применяем Венгерский 1-to-1 алгоритм к таблицам!
        tbl_match_lookup = {}
        for _, row in df_tbl_raw.iterrows():
            tbl_match_lookup[(row['A_Loc'], row['B_Loc'])] = (row['tbl_a_obj'], row['tbl_b_obj'], row['Score'])

        filtered_table_df = self.hungarian_matcher.filter_1to1_matches(df_tbl_raw[['A_Sys', 'A_Loc', 'B_Sys', 'B_Loc', 'Score']])
        
        table_pairs = []
        for _, row in filtered_table_df.iterrows():
            key = (row['A_Loc'], row['B_Loc'])
            if key in tbl_match_lookup:
                tbl_a, tbl_b, score = tbl_match_lookup[key]
                table_pairs.append((tbl_a, tbl_b, score))

        print(f"[Иерархический этап 1] Найдено 1-to-1 пар таблиц: {len(table_pairs)}")
        for tbl_a, tbl_b, score in table_pairs:
            print(f"  Таблица {tbl_a['container']} <=====> {tbl_b['container']} (Сходство: {score:.4f})")

        # 4. Локальное сопоставление колонок с Венгерским алгоритмом внутри каждой парной таблицы
        all_hierarchical_matches = []

        for tbl_a, tbl_b, tbl_score in table_pairs:
            pair_df = pd.concat([tbl_a['columns_df'], tbl_b['columns_df']], ignore_index=True)
            
            # Поиск гипотез колонок только между двумя этими таблицами
            raw_col_matches = self.hybrid_matcher.find_matches(pair_df, threshold=column_threshold)
            
            if raw_col_matches.empty:
                continue
            
            # Венгерский 1-to-1 отбор ЛОКАЛЬНО для пары таблиц
            filtered_col_matches = self.hungarian_matcher.filter_1to1_matches(raw_col_matches)
            all_hierarchical_matches.append(filtered_col_matches)

        if not all_hierarchical_matches:
            return pd.DataFrame(columns=["A_Sys", "A_Loc", "B_Sys", "B_Loc", "Base_Score", "Score", "Boosts", "A_Desc", "B_Desc"])

        # Объединяем и ранжируем результаты
        final_df = pd.concat(all_hierarchical_matches, ignore_index=True)
        final_df = final_df.drop_duplicates(subset=['A_Loc', 'B_Loc']).sort_values(by='Score', ascending=False).reset_index(drop=True)

        return final_df
