import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Данные по 3 ключевым этапам
stages = [
    'Концепция 1\n(Базовый векторный)',
    'Концепция 2\n(Иерархический)',
    'Концепция 3\n(Расширенный)'
]

precision = [5.26, 50.00, 48.63]
recall = [3.21, 51.28, 57.05]
f1_score = [3.98, 50.63, 52.51]

x = np.arange(len(stages))
width = 0.25

fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)

rects1 = ax.bar(x - width, precision, width, label='Precision (Точность)', color='#2B5C8F')
rects2 = ax.bar(x, recall, width, label='Recall (Полнота)', color='#4682B4')
rects3 = ax.bar(x + width, f1_score, width, label='F1-Score (F1-мера)', color='#E07A5F')

ax.set_ylabel('Значение метрики (%)', fontsize=11, fontweight='bold', labelpad=10)
ax.set_title('Динамика метрик качества сопоставления схем данных MIMIC-III to OMOP CDM', fontsize=12, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(stages, fontsize=10, fontweight='bold')
ax.legend(fontsize=10, loc='upper left')
ax.set_ylim(0, 70)
ax.grid(axis='y', linestyle='--', alpha=0.5)

# Добавление значений над столбцами
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords='offset points',
                    ha='center', va='bottom', fontsize=8.5, fontweight='bold')

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

plt.tight_layout()
plt.savefig('metrics_dynamics_fig5.png')
print('График Рисунок 5 успешно сохранен в файл metrics_dynamics_fig5.png!')