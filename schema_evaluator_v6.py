import os
import sys
import pandas as pd

# Добавляем текущую директорию в sys.path для корректных импортов
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from schema_benchmark_loader_v5 import MIMICtoOMOPLoader
from schema_mapping_v5 import StructuralMetadataUnifier, AdvancedHybridMatcher, DynamicVisualizer, RobustSentenceTransformerFallback
from hungarian_matcher import HungarianMatcher

class DualLogger:
    """
    Класс для дублирования вывода (stdout) как в консоль, так и в лог-файл evaluation_run.log.
    """
    def __init__(self, filename="evaluation_run.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def evaluate_predictions(predicted_df, ground_truth):
    """
    Математически строгая оценка качества выравнивания схем.
    Рассчитывает Precision, Recall и F1-Score на основе Ground Truth бенчмарка.
    """
    gt_set = set()
    for src, tgt in ground_truth:
        src_norm = str(src).strip().lower()
        tgt_norm = str(tgt).strip().lower()
        gt_set.add(frozenset([src_norm, tgt_norm]))

    if predicted_df.empty:
        return 0.0, 0.0, 0.0, [], [], list(ground_truth)

    tp_list = []
    fp_list = []
    predicted_set = set()

    for _, row in predicted_df.iterrows():
        a_loc = str(row['A_Loc']).strip().lower()
        b_loc = str(row['B_Loc']).strip().lower()
        pair_frozenset = frozenset([a_loc, b_loc])
        
        if pair_frozenset in predicted_set:
            continue
        predicted_set.add(pair_frozenset)

        if pair_frozenset in gt_set:
            tp_list.append((row['A_Loc'], row['B_Loc'], row['Score']))
        else:
            fp_list.append((row['A_Loc'], row['B_Loc'], row['Score']))

    tp = len(tp_list)
    fp = len(fp_list)
    
    fn_list = []
    for src, tgt in ground_truth:
        src_norm = str(src).strip().lower()
        tgt_norm = str(tgt).strip().lower()
        gt_frozenset = frozenset([src_norm, tgt_norm])
        if gt_frozenset not in predicted_set:
            fn_list.append((src, tgt))
            
    fn = len(fn_list)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1_score, tp_list, fp_list, fn_list


def main():
    log_file_path = "./evaluation_run.log"
    sys.stdout = DualLogger(log_file_path)

    print("=" * 75)
    print("НИР3: СКВОЗНАЯ ВЕРИФИКАЦИЯ С ВЕНГЕРСКИМ АЛГОРИТМОМ (1-TO-1 MATCHING)")
    print("=" * 75)

    # 1. Загрузка медицинского бенчмарка MIMIC-to-OMOP
    print("\nШаг 1. Загрузка бенчмарка MIMIC-to-OMOP...")
    loader = MIMICtoOMOPLoader()
    raw_schemas = loader.load_schemas()
    ground_truth = loader.load_ground_truth()

    print(f"[Загружено] Элементов схемы: {len(raw_schemas)}")
    print(f"[Загружено] Эталонных связей (Ground Truth): {len(ground_truth)}")

    # 2. Унификация и структурное обогащение метаданных
    print("\nШаг 2. Унификация метаданных и автогенерация пропущенных описаний...")
    unifier = StructuralMetadataUnifier()
    unified_df = unifier.unify(raw_schemas)
    print(f"[Выполнено] Обогащено элементов схем: {len(unified_df)}")

    # 3. Инициализация и первичный семантико-структурный поиск (Кандидаты)
    print("\nШаг 3. Запуск гибридного сопоставителя (AdvancedHybridMatcher)...")
    matcher = AdvancedHybridMatcher()
    
    if isinstance(matcher.embedder, RobustSentenceTransformerFallback):
        threshold = 0.30
    else:
        threshold = 0.45
        
    print(f"[Конфигурация] Базовый порог генерации кандидатов (Threshold): {threshold}")
    raw_matches_df = matcher.find_matches(unified_df, threshold=threshold)
    print(f"[Результат] Породировано кандидатов сопоставления: {len(raw_matches_df)}")

    # 4. Внедрение Венгерского алгоритма (1-to-1 Matching Optimization)
    print("\nШаг 4. Оптимизация методом Венгерского алгоритма (Hungarian 1-to-1 Matching)...")
    hungarian = HungarianMatcher(min_similarity_threshold=threshold)
    optimized_matches_df = hungarian.filter_1to1_matches(raw_matches_df)
    print(f"[Результат] Отфильтровано кандидатов до 1-to-1 оптимальных связей: {len(optimized_matches_df)}")

    # 5. Численный академический расчет метрик качества
    print("\nШаг 5. Расчет научных метрик выравнивания...")
    precision, recall, f1_score, tp_list, fp_list, fn_list = evaluate_predictions(optimized_matches_df, ground_truth)

    print("-" * 75)
    print(f"МЕТРИКИ КАЧЕСТВА АЛГОРИТМА ПОСЛЕ ВЕНГЕРСКОЙ ОПТИМИЗАЦИИ (MIMIC-to-OMOP):")
    print(f"  Точность (Precision): {precision:.4f} ({precision*100:.2f}%) (доля истинных связей среди предсказанных)")
    print(f"  Полнота (Recall):     {recall:.4f} ({recall*100:.2f}%) (доля найденных связей из золотого стандарта)")
    print(f"  F1-мера (F1-Score):   {f1_score:.4f} ({f1_score*100:.2f}%) (гармоническое среднее Precision и Recall)")
    print("-" * 75)

    print(f"\n[Подробно] Успешно найденные эталонные связи (True Positives) - [{len(tp_list)}]:")
    for src, tgt, score in tp_list:
        print(f"  ✔ {src} <=======> {tgt} (Score: {score:.4f})")

    if fp_list:
        print(f"\n[Подробно] Ложноположительные связи (False Positives) - [{len(fp_list)}]:")
        for src, tgt, score in fp_list[:20]:
            print(f"  ✖ {src} <=======> {tgt} (Score: {score:.4f})")

    if fn_list:
        print(f"\n[Подробно] Пропущенные эталонные связи (False Negatives) - [{len(fn_list)}]:")
        for src, tgt in fn_list[:20]:
            print(f"  ⏳ {src} <=======> {tgt}")

    # 6. Динамическая генерация графиков v6
    print("\nШаг 6. Генерация графических научных артефактов (v6)...")
    output_heatmap_path = "./semantic_heatmap_v6.png"
    output_graph_path = "./semantic_graph_v6.png"
    
    DynamicVisualizer.draw_heatmap(optimized_matches_df, save_path=output_heatmap_path, top_n=20)
    DynamicVisualizer.draw_relation_graph(optimized_matches_df, save_path=output_graph_path, top_n=20)

    print("\n[Успешно] Все верификационные этапы НИР3 завершены!")
    print("=" * 75)


if __name__ == "__main__":
    main()
