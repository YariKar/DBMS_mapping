import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

class HungarianMatcher:
    """
    Отдельный самостоятельный модуль для 1-to-1 глобальной оптимизации (Венгерский алгоритм).
    Принимает кандидаты сопоставлений от основного алгоритма (AdvancedHybridMatcher)
    и решает классическую двудольную задачу о назначениях (Bipartite Maximum Weight Matching).
    
    Цель: Найти глобально оптимальное взаимно-однозначное соответствие (1-to-1),
    которое максимизирует суммарный семантический вес всей схемы и полностью
    устраняет избыточные дублирующие связи ("многие-ко-многим").
    """
    
    def __init__(self, min_similarity_threshold=0.25):
        """
        :param min_similarity_threshold: Минимальный порог сходства, ниже которого
                                          назначенная пара отбрасывается.
        """
        self.min_similarity_threshold = min_similarity_threshold

    def filter_1to1_matches(self, matches_df: pd.DataFrame) -> pd.DataFrame:
        """
        Принимает DataFrame кандидатов с колонками:
        ['A_Sys', 'A_Loc', 'B_Sys', 'B_Loc', 'Base_Score', 'Score', 'Boosts', 'A_Desc', 'B_Desc']
        
        Возвращает отфильтрованный DataFrame строго 1-to-1 глобально оптимальных связей.
        """
        if matches_df.empty:
            return matches_df.copy()

        # 1. Извлекаем уникальные элементы источников A (Source) и B (Target)
        source_nodes = sorted(list(matches_df['A_Loc'].unique()))
        target_nodes = sorted(list(matches_df['B_Loc'].unique()))

        n_source = len(source_nodes)
        n_target = len(target_nodes)

        src_to_idx = {node: idx for idx, node in enumerate(source_nodes)}
        tgt_to_idx = {node: idx for idx, node in enumerate(target_nodes)}

        # 2. Инициализируем весовую матрицу W размерности (n_source x n_target)
        weight_matrix = np.zeros((n_source, n_target))
        match_lookup = {}

        for _, row in matches_df.iterrows():
            src = row['A_Loc']
            tgt = row['B_Loc']
            score = float(row['Score'])
            
            if src in src_to_idx and tgt in tgt_to_idx:
                i = src_to_idx[src]
                j = tgt_to_idx[tgt]
                # Запоминаем максимальный балл, если для пары найдено несколько кандидатов
                if score > weight_matrix[i, j]:
                    weight_matrix[i, j] = score
                    match_lookup[(src, tgt)] = row

        # 3. Преобразуем задачу МАКСИМИЗАЦИИ суммарного веса в задачу МИНИМИЗАЦИИ стоимости
        # Cost[i, j] = 1.0 - Weight[i, j]
        cost_matrix = 1.0 - weight_matrix

        # 4. Запускаем Венгерский алгоритм из scipy
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # 5. Собираем оптимальные 1-to-1 пары, превышающие минимальный порог сходства
        filtered_rows = []
        for i, j in zip(row_ind, col_ind):
            score = weight_matrix[i, j]
            if score >= self.min_similarity_threshold:
                src = source_nodes[i]
                tgt = target_nodes[j]
                if (src, tgt) in match_lookup:
                    filtered_rows.append(match_lookup[(src, tgt)])

        if not filtered_rows:
            return pd.DataFrame(columns=matches_df.columns)

        res_df = pd.DataFrame(filtered_rows)
        return res_df.sort_values(by="Score", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    # Быстрый модульный тест
    dummy_data = [
        {"A_Sys": "S1", "A_Loc": "P.id", "B_Sys": "S2", "B_Loc": "T.id", "Score": 0.9, "Boosts": "", "A_Desc": "", "B_Desc": ""},
        {"A_Sys": "S1", "A_Loc": "P.id", "B_Sys": "S2", "B_Loc": "T.date", "Score": 0.8, "Boosts": "", "A_Desc": "", "B_Desc": ""},
        {"A_Sys": "S1", "A_Loc": "P.date", "B_Sys": "S2", "B_Loc": "T.date", "Score": 0.95, "Boosts": "", "A_Desc": "", "B_Desc": ""}
    ]
    matcher = HungarianMatcher(min_similarity_threshold=0.3)
    res = matcher.filter_1to1_matches(pd.DataFrame(dummy_data))
    print("Модульный тест HungarianMatcher выполнен успешно!")
    print(res[["A_Loc", "B_Loc", "Score"]])
