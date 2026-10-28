import os
import sys
import pandas as pd

# Добавляем пути импорта
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from schema_benchmark_loader_v5 import MIMICtoOMOPLoader
from schema_mapping_v5 import StructuralMetadataUnifier, AdvancedHybridMatcher, DynamicVisualizer, RobustSentenceTransformerFallback
from hierarchical_matcher import HierarchicalSchemaMatcher

class DualLogger:
    """ Дублирование вывода в консоль и текстовый лог """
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
    """ Оценка Precision, Recall и F1-Score """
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
    log_file = "./evaluation_run.log"
    sys.stdout = DualLogger(log_file)

    print("=" * 75)
    print("НИР3: ИЕРАРХИЧЕСКОЕ ВЫРАВНИВАНИЕ СХЕМ С ЛОКАЛЬНЫМ ВЕНГЕРСКИМ АЛГОРИТМОМ")
    print("=" * 75)

    # 1. Загрузка бенчмарка MIMIC-to-OMOP
    print("\nШаг 1. Загрузка медицинского бенчмарка MIMIC-to-OMOP...")
    loader = MIMICtoOMOPLoader()
    raw_schemas = loader.load_schemas()
    ground_truth = loader.load_ground_truth()

    print(f"[Загружено] Элементов схемы: {len(raw_schemas)}")
    print(f"[Загружено] Эталонных связей (Ground Truth): {len(ground_truth)}")

    # 2. Унификация и обогащение метаданных
    print("\nШаг 2. Унификация метаданных и автогенерация пропущенных описаний...")
    unifier = StructuralMetadataUnifier()
    unified_df = unifier.unify(raw_schemas)
    print(f"[Выполнено] Обогащено элементов схем: {len(unified_df)}")

    # 3. Инициализация первичного и иерархического сопоставителя
    print("\nШаг 3. Запуск Иерархического сопоставителя (HierarchicalSchemaMatcher)...")
    hybrid_matcher = AdvancedHybridMatcher()
    
    # Инициализируем иерархический модуль (Table Alignment -> Local Column Matching)
    hierarchical_matcher = HierarchicalSchemaMatcher(
        hybrid_matcher=hybrid_matcher,
        table_threshold=0.10,
        top_k_tables=5
    )

    column_threshold = 0.35 if isinstance(hybrid_matcher.embedder, RobustSentenceTransformerFallback) else 0.50
    print(f"[Конфигурация] Порог косинусного сходства колонок: {column_threshold}")

    matches_df = hierarchical_matcher.find_matches(unified_df, column_threshold=column_threshold)
    print(f"[Результат] Найдено локально отфильтрованных 1-to-1 связей: {len(matches_df)}")

    # 4. Расчет академических метрик
    print("\nШаг 4. Расчет метрик качества выравнивания...")
    precision, recall, f1_score, tp_list, fp_list, fn_list = evaluate_predictions(matches_df, ground_truth)

    print("-" * 75)
    print(f"МЕТРИКИ КАЧЕСТВА ИЕРАРХИЧЕСКОГО АЛГОРИТМА (MIMIC-to-OMOP):")
    print(f"  Точность (Precision): {precision:.4f} ({precision*100:.2f}%)")
    print(f"  Полнота (Recall):     {recall:.4f} ({recall*100:.2f}%)")
    print(f"  F1-мера (F1-Score):   {f1_score:.4f} ({f1_score*100:.2f}%)")
    print("-" * 75)

    print(f"\n[Подробно] Найдено верных связей (True Positives) - [{len(tp_list)}]:")
    for src, tgt, score in tp_list[:20]:
        print(f"  ✔ {src} <=======> {tgt} (Score: {score:.4f})")

    if fp_list:
        print(f"\n[Подробно] Ложноположительные связи (False Positives) - [{len(fp_list)}]:")
        for src, tgt, score in fp_list[:15]:
            print(f"  ✖ {src} <=======> {tgt} (Score: {score:.4f})")

    if fn_list:
        print(f"\n[Подробно] Пропущенные эталонные связи (False Negatives) - [{len(fn_list)}]:")
        for src, tgt in fn_list[:15]:
            print(f"  ⏳ {src} <=======> {tgt}")

    # 5. Генерация графических артефактов
    print("\nШаг 5. Генерация научных графических артефактов (v7)...")
    output_heatmap_path = "./semantic_heatmap_v7.png"
    output_graph_path = "./semantic_graph_v7.png"
    
    DynamicVisualizer.draw_heatmap(matches_df, save_path=output_heatmap_path, top_n=20)
    DynamicVisualizer.draw_relation_graph(matches_df, save_path=output_graph_path, top_n=20)

    print("\n[Успешно] Иерархическая верификация НИР3 завершена!")
    print("=" * 75)


if __name__ == "__main__":
    main()
