"""Export the model's three input branches as PNG, SVG and PDF."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none'})
fig, ax = plt.subplots(figsize=(16, 10))
fig.patch.set_facecolor('white')
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis('off')
ink, line = '#17334c', '#8399aa'


def box(x, y, w, h, title, detail, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.005,rounding_size=0.01',
                              facecolor=color, edgecolor=line, linewidth=1.1))
    ax.text(x + w/2, y + h*.69, title, ha='center', va='center', fontsize=15, weight='bold', color=ink)
    ax.text(x + w/2, y + h*.30, detail, ha='center', va='center', fontsize=12, color=ink, linespacing=1.4)


def arrow(x, y1, y2):
    ax.annotate('', xy=(x, y2), xytext=(x, y1), arrowprops={'arrowstyle': '-|>', 'color': line, 'lw': 1.5})


ax.text(.02, .97, 'Нейроранкер: PLE + контент + attention + iALS', fontsize=22, weight='bold', color=ink)
cols = [(.02, .28, '#e9f0f6'), (.35, .30, '#e7f3f0'), (.70, .28, '#f3eee3')]
texts = [
    [('Признаки', '94 числовых + 23 категории\nТовар, CTR, контекст показа'),
     ('PLE + embeddings', 'Числа по train-интервалам\nКатегории в векторы'),
     ('MLP базы', 'Вектор признаков и logit\nПараметры фиксированы')],
    [('Кандидат + история', 'Текст, фото, атрибуты\nПросмотры и прошлые показы'),
     ('Общий MLP товаров', 'Вектор кандидата\nВекторы событий'),
     ('Attention', 'Кандидат читает историю\nТри источника, давность, маски')],
    [('Просмотры до train', 'Связи устройство — товар\nТолько train-устройства'),
     ('iALS', '32 фактора на товар\nВектор устройства из его истории'),
     ('Признаки iALS', 'Векторы, dot, cosine, нормы\nМаски наличия и счётчики')]
]
for (x, w, color), labels in zip(cols, texts):
    for y, (title, detail) in zip([.79, .59, .39], labels):
        box(x, y, w, .13, title, detail, color)
    for a, b in [(.78, .73), (.58, .53), (.38, .32)]:
        arrow(x+w/2, a, b)
box(.02, .23, .96, .08, 'Объединение', 'База + кандидат + история + их связи + 104 признака iALS', '#e9f0f6')
arrow(.5, .22, .17)
box(.02, .07, .96, .09, 'MLP → поправка к logit базы → sigmoid', 'Вероятность клика по кандидату', '#e9f0f6')
ax.text(.02, .015, 'Обучаем совместно контентный encoder, attention и MLP. PLE и факторы iALS фиксированы.',
        fontsize=12, color=ink)
fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)
for ext in ['png', 'svg', 'pdf']:
    fig.savefig(ROOT / 'docs' / ('architecture.' + ext), dpi=150, metadata={'Creator': 'Avito CTR'})
plt.close(fig)
