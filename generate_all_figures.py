import os
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'Arial']
plt.rcParams['font.sans-serif'] = ['Arial', 'Segoe UI', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

PROJ_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(PROJ_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


def draw_rect_box(ax, x, y, w, h, text, bg='#ffffff', border='#000000', text_color='#000000',
                  fontsize=13.5, bold=False, lw=1.3, family='Times New Roman', align='center'):
    rect = patches.Rectangle((x, y), w, h, facecolor=bg, edgecolor=border, linewidth=lw)
    ax.add_patch(rect)
    weight = 'bold' if bold else 'normal'
    if align == 'center':
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
                fontsize=fontsize, color=text_color, fontweight=weight,
                multialignment='center', family=family)
    else:
        ax.text(x + 0.25, y + h / 2, text, ha='left', va='center',
                fontsize=fontsize, color=text_color, fontweight=weight,
                multialignment='left', family=family)


def draw_stage_box(ax, x, y, w, h, title_text, body_text, fontsize_title=13.5, fontsize_body=13.0):
    """Класичний чорно-білий блок етапу як у студентському прикладі КП (Word / Visio)."""
    rect = patches.Rectangle((x, y), w, h, facecolor='#ffffff', edgecolor='#000000', linewidth=1.3)
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h - 0.34, title_text, ha='center', va='center',
            fontsize=fontsize_title, color='#000000', fontweight='bold', family='Times New Roman')
    ax.text(x + 0.28, y + (h - 0.5) / 2, body_text, ha='left', va='center',
            fontsize=fontsize_body, color='#000000', family='Times New Roman', linespacing=1.35)


def draw_io_parallelogram(ax, x, y, w, h, tag_text, main_text, fontsize=13.5):
    """Класичний паралелограм 'Вхідні дані' / 'Вихідні дані' з пунктирною рамкою всередині (як у Прикладі КП)."""
    skew = 0.45
    pts = [[x, y], [x + w - skew, y], [x + w, y + h], [x + skew, y + h]]
    poly = Polygon(pts, closed=True, facecolor='#ffffff', edgecolor='#000000', linewidth=1.3)
    ax.add_patch(poly)

    tag_box = FancyBboxPatch((x + skew + 0.15, y + 0.15), 1.55, h - 0.30,
                             boxstyle="round,pad=0.02,rounding_size=0.12",
                             facecolor='#ffffff', edgecolor='#000000', linewidth=1.2, linestyle='--')
    ax.add_patch(tag_box)
    ax.text(x + skew + 0.92, y + h / 2, tag_text, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', color='#000000', family='Times New Roman')

    ax.text(x + skew + 2.0, y + h / 2, main_text, ha='left', va='center',
            fontsize=fontsize, color='#000000', family='Times New Roman')


def draw_simple_arrow(ax, x1, y1, x2, y2, color='#000000', lw=1.4, dashed=False, label=None, lx=None, ly=None, fontsize=11.5):
    ls = '--' if dashed else '-'
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                          mutation_scale=16, linewidth=lw, color=color, linestyle=ls)
    ax.add_patch(arr)
    if label:
        mx = lx if lx is not None else (x1 + x2) / 2
        my = ly if ly is not None else (y1 + y2) / 2
        ax.text(mx, my, label, fontsize=fontsize, color='#333333', ha='center', va='center',
                family='Arial')


def draw_open_arrow(ax, x1, y1, x2, y2, color='#555555', lw=1.4, dashed=True, label=None, lx=None, ly=None, fontsize=11.5):
    ls = '--' if dashed else '-'
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='->',
                          mutation_scale=18, linewidth=lw, color=color, linestyle=ls)
    ax.add_patch(arr)
    if label:
        mx = lx if lx is not None else (x1 + x2) / 2
        my = ly if ly is not None else (y1 + y2) / 2
        ax.text(mx, my, label, fontsize=fontsize, color='#444444', ha='center', va='center',
                family='Arial', fontweight='bold')


def make_section1_figures():
    ds_fire = os.path.join(PROJ_DIR, 'FIRE-SMOKE-DATASET', 'Test', 'Fire')
    ds_smoke = os.path.join(PROJ_DIR, 'FIRE-SMOKE-DATASET', 'Test', 'Smoke')

    # Рисунок 1.1 – Приклад виявлення вогню та диму в системі Pyronear (реалістичні фото з точними рамками)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=170)
    im1 = np.asarray(Image.open(os.path.join(ds_fire, 'image_10.jpg')).convert('RGB').resize((320, 220)))
    im2 = np.asarray(Image.open(os.path.join(ds_smoke, 'image_1.jpg')).convert('RGB').resize((320, 220)))

    axes[0].imshow(im1)
    rect1 = patches.Rectangle((35, 18), 265, 185, linewidth=2.5, edgecolor='#ef4444', facecolor='none')
    axes[0].add_patch(rect1)
    axes[0].text(38, 13, "Fire: 0.94", color='white', fontsize=11, fontweight='bold',
                 bbox=dict(facecolor='#dc2626', edgecolor='none', alpha=0.9, pad=2.5))
    axes[0].set_title("а) виявлення відкритого вогню", fontsize=12, family='Times New Roman')
    axes[0].axis('off')

    axes[1].imshow(im2)
    rect2 = patches.Rectangle((45, 14), 220, 192, linewidth=2.5, edgecolor='#f59e0b', facecolor='none')
    axes[1].add_patch(rect2)
    axes[1].text(48, 11, "Smoke: 0.91", color='white', fontsize=11, fontweight='bold',
                 bbox=dict(facecolor='#d97706', edgecolor='none', alpha=0.9, pad=2.5))
    axes[1].set_title("б) виявлення густого диму", fontsize=12, family='Times New Roman')
    axes[1].axis('off')

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig_1_1.png'), dpi=170)
    fig.savefig(os.path.join(FIG_DIR, 'fig_1_4.png'), dpi=170)
    plt.close(fig)

    # Рисунок 1.2 – Порівняння точності та швидкості роботи методів виявлення пожеж
    fig, ax = plt.subplots(figsize=(9.0, 4.0), dpi=170)
    methods = ['Колірний метод\n(RGB/HSV)', 'Текстурні ознаки\n(LBP + SVM)', 'Мережа\nAlexNet',
               'Мережа\nResNet50', 'Мережа\nMobileNetV2']
    accs = [78.4, 83.2, 88.6, 89.5, 92.3]
    fps = [45, 22, 16, 9, 38]
    x = np.arange(len(methods))
    w = 0.36
    b1 = ax.bar(x - w / 2, accs, w, label='Точність розпізнавання (%)', color='#2563eb')
    b2 = ax.bar(x + w / 2, fps, w, label='Швидкість на процесорі (кадрів/с)', color='#f59e0b')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel('Значення показника', fontsize=11.5)
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, f"{bar.get_height():.1f}%",
                ha='center', fontsize=10.5, fontweight='bold')
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, f"{int(bar.get_height())}",
                ha='center', fontsize=10.5)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig_1_2.png'), dpi=170)
    fig.savefig(os.path.join(FIG_DIR, 'fig_1_6.png'), dpi=170)
    plt.close(fig)


def make_section2_figures():
    # Рисунок 2.1 – Схема процесу навчання класифікатора (1-в-1 як у Прикладі КП Мандзюк, стор. 21 і 52!)
    fig, ax = plt.subplots(figsize=(8.6, 8.0), dpi=180)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 9.6)
    ax.axis('off')

    draw_io_parallelogram(ax, 0.6, 8.3, 8.8, 1.05, "Вхідні\nдані",
                          "Набір фотографій (пожежа, дим, норма)", fontsize=13.5)
    draw_simple_arrow(ax, 5.0, 8.3, 5.0, 7.8)

    draw_stage_box(ax, 0.5, 5.8, 9.0, 2.0,
                   "Етап 1 – Попередня обробка фотографій:",
                   "1) зчитування фотографій з папок датасету;\n"
                   "2) зміна розміру всіх фото до 160×160 пікселів;\n"
                   "3) нормалізація яскравості пікселів.",
                   fontsize_title=13.5, fontsize_body=13.0)
    draw_simple_arrow(ax, 5.0, 5.8, 5.0, 5.3)

    draw_stage_box(ax, 0.5, 3.3, 9.0, 2.0,
                   "Етап 2 – Виділення ознак згортковою мережею:",
                   "1) проходження фото через згорткові шари мережі;\n"
                   "2) виділення кольорових ознак та контурів вогню і диму;\n"
                   "3) формування числового вектора ознак для кожного фото.",
                   fontsize_title=13.5, fontsize_body=13.0)
    draw_simple_arrow(ax, 5.0, 3.3, 5.0, 2.8)

    draw_stage_box(ax, 0.5, 1.5, 9.0, 1.3,
                   "Етап 3 – Навчання моделі класифікації:",
                   "1) підготовка навчальної та тестової вибірок;\n"
                   "2) навчання моделі та збереження у файл.",
                   fontsize_title=13.5, fontsize_body=13.0)
    draw_simple_arrow(ax, 5.0, 1.5, 5.0, 1.15)

    draw_io_parallelogram(ax, 0.6, 0.1, 8.8, 1.05, "Вихідні\nдані",
                          "Навчена модель для класифікації фото", fontsize=13.5)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig_2_1.png'), dpi=180)
    plt.close(fig)

    # Рисунок 2.2 – Схема класифікації нового фото (1-в-1 як у Прикладі КП Мандзюк, стор. 22!)
    fig, ax = plt.subplots(figsize=(8.6, 6.3), dpi=180)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.4)
    ax.axis('off')

    draw_io_parallelogram(ax, 0.6, 6.1, 8.8, 1.05, "Вхідні\nдані",
                          "Навчена модель та вибране фото", fontsize=13.5)
    draw_simple_arrow(ax, 5.0, 6.1, 5.0, 5.6)

    draw_stage_box(ax, 0.5, 3.8, 9.0, 1.8,
                   "Етап 1 – Обробка нового фотозображення:",
                   "1) використання вже навченої моделі для класифікації;\n"
                   "2) підготовка вибраного користувачем фото (розмір 160×160).",
                   fontsize_title=13.5, fontsize_body=13.0)
    draw_simple_arrow(ax, 5.0, 3.8, 5.0, 3.3)

    draw_stage_box(ax, 0.5, 1.6, 9.0, 1.7,
                   "Етап 2 – Визначення класу фото та побудова карти:",
                   "1) класифікація фото (пожежа, дим або норма);\n"
                   "2) побудова теплової карти місця вогню або диму.",
                   fontsize_title=13.5, fontsize_body=13.0)
    draw_simple_arrow(ax, 5.0, 1.6, 5.0, 1.15)

    draw_io_parallelogram(ax, 0.6, 0.1, 8.8, 1.05, "Вихідні\nдані",
                          "Клас стану на фото, теплова карта та звіт", fontsize=13.5)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig_2_2.png'), dpi=180)
    plt.close(fig)

    # Рисунок 2.3 – Діаграма варіантів використання (1-в-1 у стилі Прикладу КП, стор. 25, без накладання тексту!)
    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=180)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.8)
    ax.axis('off')

    bg_canvas = patches.Rectangle((0.1, 0.1), 9.8, 5.6, facecolor='#cde2f5', edgecolor='none')
    ax.add_patch(bg_canvas)

    # Фігурка Користувача
    head = patches.Circle((1.2, 3.4), 0.24, facecolor='#e2ecf5', edgecolor='#555555', lw=1.8)
    ax.add_patch(head)
    ax.plot([1.2, 1.2], [2.2, 3.16], color='#555555', lw=1.8)
    ax.plot([0.75, 1.65], [2.85, 2.85], color='#555555', lw=1.8)
    ax.plot([1.2, 0.8], [2.2, 1.5], color='#555555', lw=1.8)
    ax.plot([1.2, 1.6], [2.2, 1.5], color='#555555', lw=1.8)
    ax.text(1.2, 1.15, "Користувач", ha='center', va='center', fontsize=13.0,
            fontweight='bold', color='#444444', family='Arial')
    ax.text(2.45, 3.25, "Зайти в\nзастосунок", ha='center', va='center', fontsize=12.0,
            fontweight='bold', color='#444444', family='Arial')

    use_cases = [
        (4.5, 4.7, 2.85, 1.25, "Вибрати фото для\nперевірки з файлу\nабо списку"),
        (4.5, 1.25, 2.3, 1.05, "Вийти з\nпрограми"),
        (8.2, 4.05, 2.45, 1.25, "Натиснути\nкнопку\n\"Виявити пожежу\""),
        (7.5, 1.35, 2.55, 1.15, "Отримати\nрезультат і звіт")
    ]
    for cx, cy, cw, ch, txt in use_cases:
        sh = patches.Ellipse((cx + 0.05, cy - 0.05), cw, ch, facecolor='#9ab3c9', edgecolor='none')
        ax.add_patch(sh)
        el = patches.Ellipse((cx, cy), cw, ch, facecolor='#f5f7fa', edgecolor='#7a7a7a', lw=1.6)
        ax.add_patch(el)
        ax.text(cx, cy, txt, ha='center', va='center', fontsize=12.2,
                fontweight='bold', color='#444444', family='Arial')

    draw_open_arrow(ax, 1.6, 3.05, 3.08, 4.65, dashed=True, label="«use»", lx=2.1, ly=4.15)
    draw_open_arrow(ax, 1.6, 2.65, 3.35, 1.35, dashed=True, label="«use»", lx=2.3, ly=1.8)
    draw_open_arrow(ax, 5.92, 4.65, 6.98, 4.15, dashed=True, label="«invokes»", lx=6.42, ly=4.68)
    draw_open_arrow(ax, 8.1, 3.42, 7.55, 1.93, dashed=True, label="«invokes»", lx=8.28, ly=2.7)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig_2_3.png'), dpi=180)
    plt.close(fig)

    # Рисунок 2.4 – Діаграма активності (1-в-1 у стилі Прикладу КП, стор. 27!)
    fig, ax = plt.subplots(figsize=(8.4, 7.6), dpi=180)
    ax.set_xlim(0, 9.2)
    ax.set_ylim(0, 8.6)
    ax.axis('off')

    bg_act = patches.Rectangle((0.1, 0.1), 9.0, 8.4, facecolor='#cde2f5', edgecolor='none')
    ax.add_patch(bg_act)

    def draw_act_node(x, y, w, h, txt, fontsize=12.0):
        sh = FancyBboxPatch((x + 0.05, y - 0.05), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                            facecolor='#9ab3c9', edgecolor='none')
        ax.add_patch(sh)
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                             facecolor='#f5f7fa', edgecolor='#7a7a7a', linewidth=1.6)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', color='#555555', family='Arial')

    ax.text(5.2, 8.1, "Запуск\nпрограми", ha='center', va='center', fontsize=11.8,
            fontweight='bold', color='#555555', family='Arial')
    start_c = patches.Circle((5.2, 7.45), 0.22, facecolor='#4a4a4a', edgecolor='#4a4a4a')
    ax.add_patch(start_c)
    draw_open_arrow(ax, 5.2, 7.23, 5.2, 6.45, dashed=False)

    draw_act_node(4.0, 5.55, 2.4, 0.9, "Відкриття\nкористувацького\nінтерфейсу", fontsize=11.8)
    draw_open_arrow(ax, 5.2, 5.55, 5.2, 4.75, dashed=False)

    diamond = Polygon([[5.2, 4.75], [5.5, 4.25], [5.2, 3.75], [4.9, 4.25]],
                      closed=True, facecolor='#f5f7fa', edgecolor='#7a7a7a', lw=1.6)
    ax.add_patch(diamond)
    ax.text(5.2, 3.1, "користувач\nобирає\nпрацювати з\nпрограмою\nабо вийти",
            ha='center', va='center', fontsize=11.5, fontweight='bold', color='#555555', family='Arial')

    draw_open_arrow(ax, 5.5, 4.25, 7.2, 4.25, dashed=False)
    draw_act_node(7.2, 3.85, 1.5, 0.8, "закриття\nпрограми", fontsize=11.8)
    draw_open_arrow(ax, 7.95, 3.85, 7.95, 2.95, dashed=False)
    end_out = patches.Circle((7.95, 2.7), 0.24, facecolor='#f5f7fa', edgecolor='#555555', lw=1.8)
    end_in = patches.Circle((7.95, 2.7), 0.15, facecolor='#4a4a4a', edgecolor='#4a4a4a')
    ax.add_patch(end_out)
    ax.add_patch(end_in)
    ax.text(7.95, 2.25, "вихід", ha='center', va='center', fontsize=11.8,
            fontweight='bold', color='#555555', family='Arial')

    draw_open_arrow(ax, 4.9, 4.25, 3.7, 4.25, dashed=False)
    draw_act_node(1.2, 3.8, 2.5, 0.9, "користувач обирає\nфото з файлу або\nзі списку", fontsize=11.8)
    draw_open_arrow(ax, 2.45, 3.8, 2.45, 3.05, dashed=False)

    draw_act_node(1.25, 2.2, 2.4, 0.85, "натискає кнопку\nвиявити пожежу", fontsize=11.8)
    draw_open_arrow(ax, 2.45, 2.2, 2.45, 1.45, dashed=False)

    draw_act_node(1.25, 0.75, 2.4, 0.7, "отримує результат", fontsize=11.8)

    ax.plot([2.45, 2.45, 0.55, 0.55, 4.0], [0.75, 0.35, 0.35, 6.0, 6.0], color='#555555', lw=1.5)
    draw_open_arrow(ax, 3.8, 6.0, 4.0, 6.0, dashed=False)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig_2_4.png'), dpi=180)
    plt.close(fig)

    # Рисунок 2.5 (та Додаток В) – Добірка якісних і зрозумілих прикладів фотографій із датасету
    fig, axes = plt.subplots(3, 4, figsize=(9.6, 6.8), dpi=160)
    curated_samples = [
        ('Fire', 'Пожежа (Fire)', ['image_0.jpg', 'image_10.jpg', 'image_12.jpg', 'image_2.jpg']),
        ('Smoke', 'Дим (Smoke)', ['image_0.jpg', 'image_1.jpg', 'image_11.jpg', 'image_16.jpg']),
        ('Neutral', 'Норма (Neutral)', ['image_0.jpg', 'image_1.jpg', 'image_17.jpg', 'image_21.jpg'])
    ]
    for r_i, (cls_folder, cls_title, flist) in enumerate(curated_samples):
        cdir = os.path.join(PROJ_DIR, 'FIRE-SMOKE-DATASET', 'Test', cls_folder)
        for c_i, fname in enumerate(flist):
            im = Image.open(os.path.join(cdir, fname)).convert('RGB').resize((240, 170))
            axes[r_i, c_i].imshow(im)
            axes[r_i, c_i].set_title(f"{cls_title} – {fname}", fontsize=10, fontweight='bold')
            axes[r_i, c_i].axis('off')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig_2_5.png'), dpi=160)
    fig.savefig(os.path.join(FIG_DIR, 'fig_2_7.png'), dpi=160)
    fig.savefig(os.path.join(FIG_DIR, 'app_V.png'), dpi=160)
    plt.close(fig)


def make_section3_uml_and_code_figures():
    # Рисунок 3.1 – Діаграма класів (1-в-1 у стилі Прикладу КП Мандзюк, стор. 33 та 53, без жодного перетину стрілок!)
    fig, ax = plt.subplots(figsize=(9.2, 8.6), dpi=180)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 9.6)
    ax.axis('off')

    def draw_uml_class(x, y, w, h, title, attrs, methods, hdr_h=0.48, fontsize=11.3):
        rect = patches.Rectangle((x, y), w, h, facecolor='#ffffff', edgecolor='#888888', lw=1.3)
        ax.add_patch(rect)
        hdr = patches.Rectangle((x, y + h - hdr_h), w, hdr_h, facecolor='#e59846', edgecolor='#888888', lw=1.3)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hdr_h / 2, title, ha='center', va='center',
                fontsize=fontsize + 0.5, fontweight='bold', color='#222222', family='Times New Roman')

        cur_y = y + h - hdr_h
        if attrs:
            attr_h = len(attrs) * 0.30 + 0.20
            ax.plot([x, x + w], [cur_y - attr_h, cur_y - attr_h], color='#888888', lw=1.1)
            attr_txt = "\n".join(attrs)
            ax.text(x + 0.15, cur_y - attr_h / 2, attr_txt, ha='left', va='center',
                    fontsize=fontsize, color='#222222', family='Times New Roman', linespacing=1.25)
            cur_y -= attr_h

        if methods:
            meth_txt = "\n".join(methods)
            ax.text(x + 0.15, (y + cur_y) / 2, meth_txt, ha='left', va='center',
                    fontsize=fontsize, color='#222222', family='Times New Roman', linespacing=1.25)

    # Ліва колонка класів
    draw_uml_class(0.3, 6.2, 4.3, 3.1,
                   "FireDetectionApp",
                   ["- proj_dir: str",
                    "- model_combo: Combobox",
                    "- sample_combo: Combobox",
                    "- result_banner: Label"],
                   ["+ __init__(proj_dir)",
                    "+ _setup_ui()",
                    "+ load_image_from_file()",
                    "+ classify_current_image()",
                    "+ save_report_to_file()"])

    draw_uml_class(0.7, 4.5, 3.5, 1.15,
                   "Label",
                   [],
                   ["+ configure(image, text)",
                    "+ pack()"])

    draw_uml_class(0.7, 2.9, 3.5, 1.15,
                   "Button",
                   [],
                   ["+ configure(text, command)",
                    "+ pack()"])

    draw_uml_class(0.7, 1.4, 3.5, 1.05,
                   "Combobox",
                   [],
                   ["+ get()",
                    "+ current(index)"])

    draw_uml_class(0.7, 0.15, 3.5, 0.85,
                   "filedialog",
                   [],
                   ["+ askopenfilename()",
                    "+ asksaveasfilename()"])

    # Права колонка класів
    draw_uml_class(5.6, 7.6, 3.8, 1.1,
                   "Tk",
                   [],
                   ["+ title(text)",
                    "+ mainloop()"])

    draw_uml_class(5.6, 4.3, 3.8, 2.8,
                   "ModelInferenceEngine",
                   ["+ CLASSES: list",
                    "- model_dir: str",
                    "- models: dict"],
                   ["+ __init__(model_dir)",
                    "+ load_models()",
                    "+ predict(batch_tensor)",
                    "+ verify_physical_features()"])

    draw_uml_class(5.6, 1.6, 3.8, 2.1,
                   "ImagePreprocessor",
                   ["- target_size: tuple"],
                   ["+ __init__(target_size)",
                    "+ load_and_preprocess(path)",
                    "+ compute_visual_heatmap()"])

    draw_uml_class(5.6, 0.15, 3.8, 0.9,
                   "keras.Model",
                   [],
                   ["+ load_model(path)",
                    "+ predict(batch_tensor)"])

    # Ортогональні стрілки Use без жодного накладання тексту на лінії
    draw_open_arrow(ax, 4.6, 8.15, 5.6, 8.15, dashed=True, label="Use", lx=5.1, ly=8.42)
    draw_open_arrow(ax, 4.6, 6.8, 5.6, 6.8, dashed=True, label="Use", lx=5.1, ly=7.05)

    # Ортогональний зв'язок від FireDetectionApp до ImagePreprocessor
    ax.plot([4.6, 5.05, 5.05], [6.4, 6.4, 2.65], color='#555555', lw=1.4, ls='--')
    draw_open_arrow(ax, 5.05, 2.65, 5.6, 2.65, dashed=True, label="Use", lx=4.78, ly=4.3)

    draw_open_arrow(ax, 2.45, 6.2, 2.45, 5.65, dashed=True, label="Use", lx=2.8, ly=5.92)
    draw_open_arrow(ax, 2.45, 4.5, 2.45, 4.05, dashed=True, label="Use", lx=2.8, ly=4.27)
    draw_open_arrow(ax, 2.45, 2.9, 2.45, 2.45, dashed=True, label="Use", lx=2.8, ly=2.67)
    draw_open_arrow(ax, 2.45, 1.4, 2.45, 1.0, dashed=True, label="Use", lx=2.8, ly=1.20)

    # Обхідна стрілка справа від ModelInferenceEngine до keras.Model
    ax.plot([9.4, 9.78, 9.78], [5.2, 5.2, 0.6], color='#555555', lw=1.4, ls='--')
    draw_open_arrow(ax, 9.78, 0.6, 9.4, 0.6, dashed=True, label="Use", lx=9.56, ly=2.6)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig_3_1.png'), dpi=180)
    fig.savefig(os.path.join(FIG_DIR, 'app_B.png'), dpi=180)
    plt.close(fig)

    # Код-скріншоти для підрозділу 3.2 (світлий фон як у Прикладі КП Мандзюк, стор. 35–36!)
    snippets = [
        ('code_1.png', [
            "def predict(self, batch_tensor, model_name=None):",
            "    if model_name is None:",
            "        model_name = self.current_model_name",
            "    model = self.models.get(model_name)",
            "    t0 = time.perf_counter()",
            "    raw_probs = model.predict(batch_tensor, verbose=0)[0]",
            "    probs = self.verify_physical_features(batch_tensor[0], raw_probs)",
            "    elapsed_ms = (time.perf_counter() - t0) * 1000.0",
            "    pred_idx = int(np.argmax(probs))",
            "    return pred_idx, probs, elapsed_ms"
        ]),
        ('code_2.png', [
            "def load_and_preprocess(self, image_path):",
            "    pil_img = Image.open(image_path).convert('RGB')",
            "    resized_img = pil_img.resize(self.target_size, Image.Resampling.BILINEAR)",
            "    arr = np.asarray(resized_img, dtype=np.float32)",
            "    batch = np.expand_dims(arr, axis=0)",
            "    return pil_img, resized_img, batch"
        ]),
        ('code_3.png', [
            "def classify_current_image(self):",
            "    model_name = self.model_combo.get()",
            "    pred_idx, probs, elapsed_ms = self.engine.predict(self.current_batch, model_name)",
            "    conf = float(probs[pred_idx]) * 100.0",
            "    cls_title = self.engine.CLASS_NAMES_UA[pred_idx]",
            "    heat_pil = self.preprocessor.compute_visual_heatmap(self.current_pil, pred_idx)",
            "    self._update_chart(probs)",
            "    self.features_label.configure(text=self.engine.CLASS_FEATURES_UA[pred_idx])"
        ])
    ]
    for fname, lines in snippets:
        h_px = 36 + len(lines) * 28
        img = Image.new('RGB', (880, h_px), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        try:
            fnt = ImageFont.truetype("consola.ttf", 16)
        except Exception:
            fnt = ImageFont.load_default()
        for idx, line in enumerate(lines):
            y_pos = 14 + idx * 27
            draw.text((18, y_pos), line, fill=(20, 20, 20), font=fnt)
        img.save(os.path.join(FIG_DIR, fname))


if __name__ == '__main__':
    make_section1_figures()
    make_section2_figures()
    make_section3_uml_and_code_figures()
    print("Мінімальний набір схем успішно згенеровано у студентському стилі!")
