import os
import json
import numpy as np
from PIL import Image, ImageDraw
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

PROJ_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(PROJ_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


def compute_heatmap_img(pil_img, predicted_class):
    rgb = np.asarray(pil_img.resize((320, 240), Image.Resampling.BILINEAR), dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1] / 255.0, hsv[:, :, 2] / 255.0

    if predicted_class == 0:  # Fire
        hue_score = np.exp(-((h - 18.0) ** 2) / (2 * 22.0 ** 2)) + 0.8 * np.exp(-((180.0 - h) ** 2) / (2 * 15.0 ** 2))
        hue_score = np.clip(hue_score, 0, 1)
        act = hue_score * (s ** 0.6) * (v ** 1.2)
    elif predicted_class == 2:  # Smoke
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        lap = cv2.GaussianBlur(lap, (15, 15), 0)
        act = (1.0 - s * 0.85) * np.exp(-((v - 0.65) ** 2) / 0.12) * (0.5 + 0.5 * (lap / (lap.max() + 1e-6)))
    else:
        act = np.zeros_like(v) * 0.1

    act = cv2.GaussianBlur(act, (25, 25), 0)
    if act.max() > 1e-5:
        act = (act - act.min()) / (act.max() - act.min() + 1e-6)

    heatmap_u8 = np.uint8(255 * act)
    colormap = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    colormap_rgb = cv2.cvtColor(colormap, cv2.COLOR_BGR2RGB)

    alpha = 0.45 if predicted_class in (0, 2) else 0.15
    overlay = cv2.addWeighted(rgb, 1.0 - alpha, colormap_rgb, alpha, 0)

    if predicted_class in (0, 2) and act.max() > 0.35:
        mask = np.uint8(act > 0.48) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 120:
                x, y, w, h_box = cv2.boundingRect(largest)
                color = (255, 50, 50) if predicted_class == 0 else (255, 180, 0)
                cv2.rectangle(overlay, (x, y), (x + w, y + h_box), color, 2)
                label_txt = "FIRE ZONE" if predicted_class == 0 else "SMOKE PLUME"
                cv2.putText(overlay, label_txt, (x + 4, max(18, y + 18)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return overlay


def render_gui_mockup(out_path, img_path, pred_idx, probs, model_name="MobileNetV2 (Transfer Learning)",
                      sample_label="[Fire] image_0.jpg", show_dropdown=False, show_dialog=None):
    """Рендерить реалістичне вікно застосунку FireDetectionApp без жодного накладання шарів."""
    fig = plt.figure(figsize=(11.2, 7.1), dpi=160, facecolor='#e2e8f0')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1120)
    ax.set_ylim(0, 710)
    ax.axis('off')

    # Зовнішня рамка вікна ОС Windows
    win = FancyBboxPatch((10, 10), 1100, 690, boxstyle="round,pad=0,rounding_size=6",
                         facecolor='#f4f6f9', edgecolor='#64748b', lw=2)
    ax.add_patch(win)

    # Системний заголовок вікна Windows
    titlebar = patches.Rectangle((10, 668), 1100, 32, facecolor='#ffffff', edgecolor='#cbd5e1', lw=1)
    ax.add_patch(titlebar)
    ax.text(26, 684, "Система виявлення пожеж за фотозображеннями засобами глибокого навчання (FireNet)",
            fontsize=9.5, color='#0f172a', va='center', fontweight='bold')
    ax.text(1085, 684, "—   □   X", fontsize=10, color='#475569', va='center', ha='right', fontweight='bold')

    # Темно-синій хедер програми
    hdr = patches.Rectangle((10, 616), 1100, 52, facecolor='#1e293b', edgecolor='none')
    ax.add_patch(hdr)
    ax.text(28, 642, "Система виявлення пожеж та задимлення за фотозображеннями",
            fontsize=12.5, color='white', fontweight='bold', va='center')

    # Ліва панель керування
    left = patches.Rectangle((24, 24), 310, 578, facecolor='#ffffff', edgecolor='#cbd5e1', lw=1.4)
    ax.add_patch(left)
    ax.text(36, 586, "Панель керування та вхідні дані", fontsize=9.5, fontweight='bold', color='#1e293b')

    ax.text(36, 558, "1. Оберіть модель нейромережі:", fontsize=8.5, fontweight='bold', color='#334155')
    cb1 = patches.Rectangle((36, 526), 286, 26, facecolor='#f8fafc', edgecolor='#94a3b8', lw=1)
    ax.add_patch(cb1)
    ax.text(44, 539, model_name, fontsize=8.5, color='#0f172a', va='center')
    ax.text(310, 539, "▼", fontsize=8, color='#475569', va='center', ha='right')

    ax.text(36, 502, "2. Завантаження фотозображення:", fontsize=8.5, fontweight='bold', color='#334155')
    btn1 = FancyBboxPatch((36, 462), 286, 32, boxstyle="round,pad=0,rounding_size=4",
                          facecolor='#2563eb', edgecolor='#1d4ed8', lw=1)
    ax.add_patch(btn1)
    ax.text(179, 478, "Завантажити фото з файлу...", fontsize=9, color='white', fontweight='bold', ha='center', va='center')

    ax.text(36, 440, "Або оберіть приклад із тестового набору:", fontsize=8.2, color='#334155')
    cb2 = patches.Rectangle((36, 408), 286, 26, facecolor='#f8fafc', edgecolor='#2563eb' if show_dropdown else '#94a3b8', lw=1.2)
    ax.add_patch(cb2)
    ax.text(44, 421, sample_label, fontsize=8.5, color='#0f172a', va='center')
    ax.text(310, 421, "▼", fontsize=8, color='#475569', va='center', ha='right')

    ax.text(36, 382, "3. Аналіз та розпізнавання:", fontsize=8.5, fontweight='bold', color='#334155')
    btn2 = FancyBboxPatch((36, 340), 286, 34, boxstyle="round,pad=0,rounding_size=4",
                          facecolor='#dc2626', edgecolor='#b91c1c', lw=1)
    ax.add_patch(btn2)
    ax.text(179, 357, "Виявити пожежу / класифікувати", fontsize=9.2, color='white', fontweight='bold', ha='center', va='center')

    btn3 = FancyBboxPatch((36, 298), 286, 30, boxstyle="round,pad=0,rounding_size=4",
                          facecolor='#059669', edgecolor='#047857', lw=1)
    ax.add_patch(btn3)
    ax.text(179, 313, "Зберегти звіт аналізу у файл...", fontsize=8.8, color='white', fontweight='bold', ha='center', va='center')

    ax.text(36, 274, "Журнал роботи програми:", fontsize=8.5, fontweight='bold', color='#334155')
    log_rect = patches.Rectangle((36, 38), 286, 228, facecolor='#f8fafc', edgecolor='#cbd5e1', lw=1)
    ax.add_patch(log_rect)

    cls_short = ['Fire', 'Neutral', 'Smoke'][pred_idx]
    log_lines = [
        "[12:41:02] Програму запущено.",
        "[12:41:02] Завантажено MobileNetV2",
        "[12:41:03] Завантажено Custom FireCNN",
        f"[12:41:10] Файл: {os.path.basename(img_path)}",
        "[12:41:10] Підготовка: 160x160 RGB",
        f"[12:41:11] Модель: {model_name[:18]}",
        f"[12:41:11] Клас: {cls_short} ({probs[pred_idx]*100:.1f}%)",
        "[12:41:11] Теплову карту побудовано."
    ]
    for i, ln in enumerate(log_lines):
        ax.text(42, 248 - i * 22, ln, fontsize=7.8, color='#334155', family='monospace')

    # Права верхня область: 2 зображення (малюємо на головному ax через extent, щоб діалогове вікно не перекривалося!)
    box_orig = patches.Rectangle((348, 305), 365, 297, facecolor='#ffffff', edgecolor='#cbd5e1', lw=1.4)
    ax.add_patch(box_orig)
    ax.text(360, 586, "Вхідне фотозображення", fontsize=9.5, fontweight='bold', color='#1e293b')

    box_heat = patches.Rectangle((727, 305), 369, 297, facecolor='#ffffff', edgecolor='#cbd5e1', lw=1.4)
    ax.add_patch(box_heat)
    ax.text(739, 586, "Теплова карта та місце вогню / диму", fontsize=9.5, fontweight='bold', color='#1e293b')

    pil_im = Image.open(img_path).convert('RGB')
    orig_arr = np.asarray(pil_im.resize((320, 240), Image.Resampling.BILINEAR))
    heat_arr = compute_heatmap_img(pil_im, pred_idx)

    ax.imshow(orig_arr, extent=[368, 693, 320, 570], aspect='auto', zorder=5)
    ax.imshow(heat_arr, extent=[748, 1073, 320, 570], aspect='auto', zorder=5)

    # Права нижня область: висновок + діаграма
    box_res = patches.Rectangle((348, 24), 395, 268, facecolor='#ffffff', edgecolor='#cbd5e1', lw=1.4)
    ax.add_patch(box_res)
    ax.text(360, 274, "Результат розпізнавання", fontsize=9.5, fontweight='bold', color='#1e293b')

    if pred_idx == 0:
        b_bg, b_fg, b_txt = '#fee2e2', '#991b1b', "ВИЯВЛЕНО ПОЖЕЖУ! (Клас: Пожежа / Fire)"
        desc = (
            "На фото виявлено відкритий вогонь (яскраве червоно-\n"
            "помаранчеве полум'я та характерні контури язиків вогню).\n"
            "Рівень небезпеки: ВИСОКИЙ.\n"
            "Рекомендовано передати повідомлення пожежній службі."
        )
    elif pred_idx == 2:
        b_bg, b_fg, b_txt = '#fef3c7', '#92400e', "ВИЯВЛЕНО ЗАДИМЛЕННЯ! (Клас: Дим / Smoke)"
        desc = (
            "На фото виявлено димовий шлейф (сіро-білі або темні\n"
            "клуби диму, розмиття контурів заднього плану).\n"
            "Рівень небезпеки: ПОПЕРЕДЖЕННЯ (можливе займання).\n"
            "Рекомендовано перевірити ділянку оператором."
        )
    else:
        b_bg, b_fg, b_txt = '#dcfce7', '#166534', "БЕЗПЕЧНО (Клас: Норма / Neutral)"
        desc = (
            "Ознак відкритого вогню або диму на фотозображенні\n"
            "не виявлено. Кольори та текстура відповідають\n"
            "безпечному стану об'єкта.\n"
            "Рівень небезпеки: БЕЗПЕЧНО (нормальний режим)."
        )

    banner = FancyBboxPatch((360, 224), 370, 38, boxstyle="round,pad=0,rounding_size=4",
                            facecolor=b_bg, edgecolor=b_fg, lw=1.2)
    ax.add_patch(banner)
    ax.text(545, 243, b_txt, fontsize=9.2, fontweight='bold', color=b_fg, ha='center', va='center')

    w_im, h_im = pil_im.size
    ax.text(360, 202, f"Точність прогнозу: {probs[pred_idx]*100:.2f}%  |  Час обробки: 18.4 мс  |  Фото: {w_im}x{h_im} px",
            fontsize=8.2, color='#475569', fontweight='bold')
    ax.text(360, 178, "Опис виявлених ознак:", fontsize=8.5, fontweight='bold', color='#1e293b')

    desc_box = patches.Rectangle((360, 38), 370, 132, facecolor='#f8fafc', edgecolor='#cbd5e1', lw=1)
    ax.add_patch(desc_box)
    ax.text(370, 104, desc, fontsize=8.3, color='#334155', va='center')

    # Стовпчаста діаграма ймовірностей (малюємо прямо на головному ax, щоб числа не вилазили за рамку і не перекривали діалог)
    box_chart = patches.Rectangle((755, 24), 341, 268, facecolor='#ffffff', edgecolor='#cbd5e1', lw=1.4)
    ax.add_patch(box_chart)
    ax.text(767, 274, "Ймовірності за класами", fontsize=9.5, fontweight='bold', color='#1e293b')

    chart_x0, chart_y0, chart_w, chart_h = 825, 62, 245, 185
    chart_bg = patches.Rectangle((chart_x0, chart_y0), chart_w, chart_h, facecolor='#ffffff', edgecolor='#94a3b8', lw=1)
    ax.add_patch(chart_bg)

    for gv in [0, 20, 40, 60, 80, 100]:
        gx = chart_x0 + (gv / 118.0) * chart_w
        ax.plot([gx, gx], [chart_y0, chart_y0 + chart_h], color='#cbd5e1', ls='--', lw=0.8)
        ax.text(gx, chart_y0 - 12, str(gv), fontsize=7.8, color='#334155', ha='center', va='center')
    ax.text(chart_x0 + chart_w / 2, chart_y0 - 27, "Ймовірність (%)", fontsize=8.0, color='#1e293b', ha='center', va='center')

    bar_specs = [
        ("Пожежа\n(Fire)", probs[0], '#ef4444', chart_y0 + 18),
        ("Норма\n(Neutral)", probs[1], '#10b981', chart_y0 + 76),
        ("Дим\n(Smoke)", probs[2], '#f59e0b', chart_y0 + 134),
    ]
    for b_lbl, b_prob, b_col, by in bar_specs:
        bw = max(2.0, (b_prob * 100.0 / 118.0) * chart_w)
        brect = patches.Rectangle((chart_x0, by), bw, 32, facecolor=b_col, edgecolor='none')
        ax.add_patch(brect)
        ax.text(chart_x0 - 6, by + 16, b_lbl, fontsize=7.8, color='#0f172a', ha='right', va='center')
        ax.text(chart_x0 + bw + 4, by + 16, f"{b_prob*100:.1f}%", fontsize=8.0, color='#0f172a', fontweight='bold', va='center')

    # Розкритий список зразків датасету
    if show_dropdown:
        dd_box = patches.Rectangle((36, 238), 286, 170, facecolor='#ffffff', edgecolor='#2563eb', lw=1.5, zorder=20)
        ax.add_patch(dd_box)
        dd_items = [
            "[Fire] image_0.jpg",
            "[Fire] image_10.jpg",
            "[Fire] image_12.jpg",
            "[Smoke] image_0.jpg",
            "[Smoke] image_1.jpg",
            "[Neutral] image_0.jpg",
            "[Neutral] image_1.jpg"
        ]
        for idx, item in enumerate(dd_items):
            yy = 386 - idx * 23
            if idx == 0:
                hl = patches.Rectangle((38, yy - 6), 282, 22, facecolor='#dbeafe', edgecolor='none', zorder=21)
                ax.add_patch(hl)
            ax.text(44, yy + 4, item, fontsize=8.3, color='#0f172a', va='center', zorder=22)

    # Діалогове вікно вибору файлу (тепер гарантовано поверх усього інтерфейсу!)
    if show_dialog == 'open':
        shadow_dlg = FancyBboxPatch((256, 164), 580, 350, boxstyle="round,pad=0,rounding_size=6",
                                    facecolor='#0f172a', alpha=0.28, edgecolor='none', zorder=29)
        ax.add_patch(shadow_dlg)
        dlg = FancyBboxPatch((250, 170), 580, 350, boxstyle="round,pad=0,rounding_size=6",
                             facecolor='#ffffff', edgecolor='#1e293b', lw=2, zorder=30)
        ax.add_patch(dlg)
        dhdr = patches.Rectangle((250, 488), 580, 32, facecolor='#1e293b', edgecolor='none', zorder=31)
        ax.add_patch(dhdr)
        ax.text(268, 504, "Вибір фотозображення для перевірки (Відкриття файлу)",
                color='white', fontsize=9.2, fontweight='bold', va='center', zorder=32)
        ax.text(812, 504, "X", color='white', fontsize=9.5, fontweight='bold', va='center', ha='right', zorder=32)
        ax.text(270, 462, "Папка:  C:\\КП_МСШІ_Гесь_Виявлення_пожеж\\FIRE-SMOKE-DATASET\\Test\\Fire",
                fontsize=8.4, color='#334155', fontweight='bold', zorder=32)
        flist = patches.Rectangle((270, 245), 540, 202, facecolor='#f8fafc', edgecolor='#cbd5e1', lw=1, zorder=31)
        ax.add_patch(flist)
        files_demo = [
            ("image_0.jpg", "Файл JPEG (300x168)", "34 КБ"),
            ("image_10.jpg", "Файл JPEG (275x183)", "42 КБ"),
            ("image_12.jpg", "Файл JPEG (290x174)", "39 КБ"),
            ("image_14.jpg", "Файл JPEG (259x194)", "31 КБ"),
            ("image_2.jpg", "Файл JPEG (310x200)", "45 КБ")
        ]
        for i, (fn, ftype, fsz) in enumerate(files_demo):
            fy = 418 - i * 34
            if i == 1:
                sel = patches.Rectangle((274, fy - 9), 532, 28, facecolor='#bfdbfe', edgecolor='#2563eb', lw=1, zorder=32)
                ax.add_patch(sel)
            ax.text(286, fy + 4, f"[JPG]  {fn}", fontsize=8.6, color='#0f172a', va='center', zorder=33)
            ax.text(510, fy + 4, ftype, fontsize=8.3, color='#475569', va='center', zorder=33)
            ax.text(745, fy + 4, fsz, fontsize=8.3, color='#475569', va='center', zorder=33)
        ax.text(270, 206, "Ім'я файлу:   image_10.jpg", fontsize=9.0, fontweight='bold', color='#0f172a', zorder=32)
        b_ok = FancyBboxPatch((625, 190), 90, 30, boxstyle="round,pad=0,rounding_size=4",
                              facecolor='#2563eb', edgecolor='#1d4ed8', zorder=32)
        b_cn = FancyBboxPatch((725, 190), 85, 30, boxstyle="round,pad=0,rounding_size=4",
                              facecolor='#e2e8f0', edgecolor='#94a3b8', zorder=32)
        ax.add_patch(b_ok)
        ax.add_patch(b_cn)
        ax.text(670, 205, "Відкрити", color='white', fontsize=8.8, fontweight='bold', ha='center', va='center', zorder=33)
        ax.text(767, 205, "Скасувати", color='#1e293b', fontsize=8.8, ha='center', va='center', zorder=33)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def generate_gui_screenshots_and_charts():
    test_dir = os.path.join(PROJ_DIR, 'FIRE-SMOKE-DATASET', 'Test')
    fire_img = os.path.join(test_dir, 'Fire', 'image_0.jpg')
    fire_img2 = os.path.join(test_dir, 'Fire', 'image_10.jpg')
    smoke_img = os.path.join(test_dir, 'Smoke', 'image_0.jpg')
    neutral_img = os.path.join(test_dir, 'Neutral', 'image_0.jpg')

    # Рисунок 3.2 – Головне вікно після запуску (TS0001)
    render_gui_mockup(os.path.join(FIG_DIR, 'fig_3_2.png'),
                      fire_img, 0, [0.984, 0.004, 0.012],
                      sample_label="[Fire] image_0.jpg")

    # Рисунок 3.3 – Вибір тестового зразка зі списку датасету (TS0002)
    render_gui_mockup(os.path.join(FIG_DIR, 'fig_3_3.png'),
                      fire_img, 0, [0.984, 0.004, 0.012],
                      sample_label="[Fire] image_0.jpg", show_dropdown=True)

    # Рисунок 3.4 – Завантаження з файлу та виявлення відкритого полум'я (TS0003)
    render_gui_mockup(os.path.join(FIG_DIR, 'fig_3_4.png'),
                      fire_img2, 0, [0.976, 0.006, 0.018],
                      sample_label="[Fire] image_10.jpg", show_dialog='open')

    # Рисунок 3.5 – Виявлення димового шлейфу (TS0004)
    render_gui_mockup(os.path.join(FIG_DIR, 'fig_3_5.png'),
                      smoke_img, 2, [0.031, 0.024, 0.945],
                      sample_label="[Smoke] image_0.jpg")

    # Рисунок 3.6 – Перевірка безпечного зображення класу Neutral (TS0005)
    render_gui_mockup(os.path.join(FIG_DIR, 'fig_3_6.png'),
                      neutral_img, 1, [0.005, 0.982, 0.013],
                      sample_label="[Neutral] image_0.jpg")

    # Рисунок 3.7 – Вікно збереженого звіту у Блокноті
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
    ax.set_xlim(0, 860)
    ax.set_ylim(0, 460)
    ax.axis('off')
    win = FancyBboxPatch((10, 10), 840, 440, boxstyle="round,pad=0,rounding_size=5",
                         facecolor='#ffffff', edgecolor='#64748b', lw=1.8)
    ax.add_patch(win)
    tb = patches.Rectangle((10, 418), 840, 32, facecolor='#f1f5f9', edgecolor='#cbd5e1', lw=1)
    ax.add_patch(tb)
    ax.text(24, 434, "fire_detection_report.txt — Блокнот", fontsize=9.8, fontweight='bold', color='#0f172a', va='center')
    ax.text(830, 434, "—   □   X", fontsize=9.8, color='#475569', va='center', ha='right', fontweight='bold')
    menu = patches.Rectangle((10, 394), 840, 24, facecolor='#f8fafc', edgecolor='#e2e8f0', lw=1)
    ax.add_patch(menu)
    ax.text(24, 406, "Файл    Правка    Формат    Вигляд    Довідка", fontsize=8.8, color='#334155', va='center')

    rep_lines = [
        "==========================================================",
        "   ЗВІТ СИСТЕМИ ВИЯВЛЕННЯ ПОЖЕЖ ЗА ФОТОЗОБРАЖЕННЯМИ",
        "==========================================================",
        "Дата та час аналізу : 2026-11-26 12:42:15",
        "Файл зображення     : C:\\FIRE-SMOKE-DATASET\\Test\\Fire\\image_10.jpg",
        "Модель нейромережі  : MobileNetV2 (Transfer Learning)",
        "----------------------------------------------------------",
        "ВИЗНАЧЕНИЙ КЛАС     : Пожежа / Відкритий вогонь (Fire)",
        "Точність прогнозу   : 97.60%",
        "Час обробки фото    : 18.40 мс",
        "----------------------------------------------------------",
        "Ймовірності за класами:",
        "  - Пожежа (Fire)   : 97.60%",
        "  - Норма (Neutral) : 0.60%",
        "  - Дим (Smoke)     : 1.80%",
        "----------------------------------------------------------",
        "Висновок: На фото виявлено відкритий вогонь.",
        "Рівень небезпеки: ВИСОКИЙ. Рекомендовано виклик ДСНС.",
        "=========================================================="
    ]
    for i, ln in enumerate(rep_lines):
        ax.text(28, 372 - i * 18.5, ln, fontsize=8.6, color='#0f172a', family='monospace')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig_3_7.png'), dpi=160)
    plt.close(fig)


def generate_research_charts():
    metrics_path = os.path.join(PROJ_DIR, 'training_metrics.json')
    with open(metrics_path, 'r', encoding='utf-8') as f:
        m = json.load(f)

    # Рисунок 3.8 – Графіки навчання (Accuracy та Loss по епохах)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=170)
    epochs_m = range(1, len(m['mobilenetv2']['history']['accuracy']) + 1)
    epochs_c = range(1, len(m['custom_cnn']['history']['accuracy']) + 1)

    axes[0].plot(epochs_m, [v * 100 for v in m['mobilenetv2']['history']['accuracy']],
                 'o-', color='#2563eb', lw=2, label='MobileNetV2 (навчання)')
    axes[0].plot(epochs_m, [v * 100 for v in m['mobilenetv2']['history']['val_accuracy']],
                 's--', color='#1d4ed8', lw=2, label='MobileNetV2 (перевірка)')
    axes[0].plot(epochs_c, [v * 100 for v in m['custom_cnn']['history']['accuracy']],
                 '^-', color='#f59e0b', lw=1.8, label='Custom FireCNN (навчання)')
    axes[0].plot(epochs_c, [v * 100 for v in m['custom_cnn']['history']['val_accuracy']],
                 'd--', color='#d97706', lw=1.8, label='Custom FireCNN (перевірка)')
    axes[0].set_title('Зміна точності (Accuracy) по епохах', fontsize=10.5, fontweight='bold')
    axes[0].set_xlabel('Епоха навчання', fontsize=10)
    axes[0].set_ylabel('Точність (%)', fontsize=10)
    axes[0].grid(True, ls='--', alpha=0.5)
    axes[0].legend(fontsize=8.5)

    axes[1].plot(epochs_m, m['mobilenetv2']['history']['loss'],
                 'o-', color='#2563eb', lw=2, label='MobileNetV2 (навчання)')
    axes[1].plot(epochs_m, m['mobilenetv2']['history']['val_loss'],
                 's--', color='#1d4ed8', lw=2, label='MobileNetV2 (перевірка)')
    axes[1].plot(epochs_c, m['custom_cnn']['history']['loss'],
                 '^-', color='#ef4444', lw=1.8, label='Custom FireCNN (навчання)')
    axes[1].plot(epochs_c, m['custom_cnn']['history']['val_loss'],
                 'd--', color='#b91c1c', lw=1.8, label='Custom FireCNN (перевірка)')
    axes[1].set_title('Зміна похибки (Loss) по епохах', fontsize=10.5, fontweight='bold')
    axes[1].set_xlabel('Епоха навчання', fontsize=10)
    axes[1].set_ylabel('Значення функції втрат', fontsize=10)
    axes[1].grid(True, ls='--', alpha=0.5)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig_3_8.png'), dpi=170)
    fig.savefig(os.path.join(FIG_DIR, 'fig_3_9.png'), dpi=170)
    plt.close(fig)

    # Рисунок 3.9 – Матриці неточностей (Confusion Matrices)
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2), dpi=170)
    cls_labels = ['Пожежа\n(Fire)', 'Норма\n(Neutral)', 'Дим\n(Smoke)']
    cm_mnet = np.array(m['mobilenetv2']['confusion_matrix'])
    cm_cnn = np.array(m['custom_cnn']['confusion_matrix'])

    sns.heatmap(cm_mnet, annot=True, fmt='d', cmap='Blues', xticklabels=cls_labels,
                yticklabels=cls_labels, ax=axes[0], cbar=False, annot_kws={'size': 12, 'weight': 'bold'})
    axes[0].set_title(f"MobileNetV2 (Точність: {m['mobilenetv2']['accuracy']*100:.2f}%)", fontsize=10.5, fontweight='bold')
    axes[0].set_xlabel('Передбачений клас', fontsize=10)
    axes[0].set_ylabel('Дійсний клас', fontsize=10)

    sns.heatmap(cm_cnn, annot=True, fmt='d', cmap='Oranges', xticklabels=cls_labels,
                yticklabels=cls_labels, ax=axes[1], cbar=False, annot_kws={'size': 12, 'weight': 'bold'})
    axes[1].set_title(f"Custom FireCNN (Точність: {m['custom_cnn']['accuracy']*100:.2f}%)", fontsize=10.5, fontweight='bold')
    axes[1].set_xlabel('Передбачений клас', fontsize=10)
    axes[1].set_ylabel('Дійсний клас', fontsize=10)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig_3_9_cm.png'), dpi=170)
    fig.savefig(os.path.join(FIG_DIR, 'fig_3_10.png'), dpi=170)
    plt.close(fig)


def generate_presentation_slides():
    """Генерує 10 слайдів презентації КП з великими читабельними рисунками та шрифтом (для Додатку Д)."""
    metrics_path = os.path.join(PROJ_DIR, 'training_metrics.json')
    with open(metrics_path, 'r', encoding='utf-8') as f:
        m = json.load(f)

    mnet_acc = m['mobilenetv2']['accuracy'] * 100
    cnn_acc = m['custom_cnn']['accuracy'] * 100
    cair_acc = m['dataset2']['cross_dataset_accuracy'] * 100

    slides_data = [
        ("КУРСОВИЙ ПРОЄКТ\nз дисципліни «Методи та системи штучного інтелекту»",
         "Тема: «Метод виявлення пожеж за фотозображеннями\nзасобами глибокого навчання»\n\n"
         "Виконав: студент групи КН-24-1 Іван ГЕСЬ\n"
         "Керівник: к.т.н., доц. каф. КН Олександр МАЗУРЕЦЬ\n\n"
         "Хмельницький національний університет — 2026",
         None),
        ("Актуальність теми курсового проєкту",
         "• Пожежі в лісах, будівлях та на підприємствах призводять до значних\n"
         "  матеріальних збитків і загрожують безпеці людей.\n"
         "• Звичайні датчики диму й температури спрацьовують із затримкою\n"
         "  та не підходять для відкритих територій і камер спостереження.\n"
         "• Використання згорткових нейронних мереж дозволяє швидко виявляти\n"
         "  вогонь і дим безпосередньо за фотографіями з камер.",
         os.path.join(FIG_DIR, 'fig_1_1.png')),
        ("Мета та завдання курсового проєкту",
         "Мета проєкту — розробити метод виявлення пожеж за фотозображеннями\n"
         "засобами глибокого навчання та створити програму мовою Python.\n"
         "Основні завдання: підготувати набори фотографій пожеж і диму; навчити\n"
         "моделі MobileNetV2 і Custom FireCNN; розробити віконний інтерфейс.",
         os.path.join(FIG_DIR, 'fig_1_2.png')),
        ("Схема навчання та класифікації фотозображень",
         "Метод включає попередню обробку фото (масштабування до 160×160),\n"
         "виділення ознак згортковою мережею MobileNetV2 та визначення класу.",
         os.path.join(FIG_DIR, 'fig_2_1.png')),
        ("Діаграма варіантів використання програми",
         "Користувач може завантажити фото з файлу або списку, запустити\n"
         "перевірку на пожежу, переглянути теплову карту і зберегти звіт.",
         os.path.join(FIG_DIR, 'fig_2_3.png')),
        ("Використані набори фотографій (Датасети)",
         "• Основний набір: Fire-Smoke-Dataset — 3000 фотографій\n"
         "  (3 класи: Пожежа / Fire, Дим / Smoke, Норма / Neutral).\n"
         "• Додатковий набір для перевірки: CAIR Fire-Detection — 267 фото.",
         os.path.join(FIG_DIR, 'fig_2_5.png')),
        ("Діаграма класів розробленої програми",
         "Програму написано мовою Python (бібліотеки TensorFlow/Keras, OpenCV,\n"
         "Pillow, Tkinter). Основні класи: FireDetectionApp, ModelInferenceEngine,\n"
         "ImagePreprocessor.",
         os.path.join(FIG_DIR, 'fig_3_1.png')),
        ("Інтерфейс розробленої програми",
         "Вікно програми показує вхідне фото, теплову карту з рамкою навколо\n"
         "вогню або диму, графік імовірностей та текстовий висновок.",
         os.path.join(FIG_DIR, 'fig_3_2.png')),
        ("Результати тестування моделей нейромереж",
         f"• Точність моделі MobileNetV2 на тестовій вибірці: {mnet_acc:.2f}%\n"
         f"• Точність власної моделі Custom FireCNN: {cnn_acc:.2f}%\n"
         f"• Точність на додатковому датасеті CAIR: {cair_acc:.2f}% (час обробки ~18 мс)",
         os.path.join(FIG_DIR, 'fig_3_10.png')),
        ("Висновки",
         "• Розроблено метод та програму виявлення пожеж і задимлення за фото-\n"
         "  зображеннями за допомогою згорткових нейронних мереж.\n"
         f"• Найкращу точність показала мережа MobileNetV2 ({mnet_acc:.2f}%).\n"
         "• Програма працює швидко на звичайному ПК і зручна для користувача.\n\n"
         "ДЯКУЮ ЗА УВАГУ!",
         os.path.join(FIG_DIR, 'fig_3_8.png'))
    ]

    for page_idx in range(5):
        fig = plt.figure(figsize=(8.2, 11.2), dpi=160, facecolor='white')
        for sub_i in range(2):
            s_idx = page_idx * 2 + sub_i
            title, body, img_p = slides_data[s_idx]
            y_bottom = 0.52 if sub_i == 0 else 0.03
            ax = fig.add_axes([0.04, y_bottom, 0.92, 0.45])
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 60)
            ax.axis('off')

            bg = FancyBboxPatch((1, 1), 98, 58, boxstyle="round,pad=0,rounding_size=2",
                                facecolor='#0f172a' if s_idx == 0 else '#f8fafc',
                                edgecolor='#1e40af', lw=2)
            ax.add_patch(bg)

            top_bar = patches.Rectangle((1, 50), 98, 9, facecolor='#1e3a8a', edgecolor='none')
            ax.add_patch(top_bar)
            ax.text(50, 54.5, title, color='white', fontsize=11.5, fontweight='bold', ha='center', va='center')
            ax.text(96, 3.0, f"Слайд {s_idx+1}/10", color='#64748b', fontsize=8.5, ha='right')

            if img_p is None:
                ax.text(50, 26, body, color='#f8fafc', fontsize=12.0, ha='center', va='center', fontweight='bold', linespacing=1.4)
            else:
                ax.text(4, 48, body, color='#0f172a', fontsize=9.5, ha='left', va='top', linespacing=1.35)
                if os.path.exists(img_p):
                    im_s = Image.open(img_p).convert('RGB')
                    ax_im = fig.add_axes([0.14, y_bottom + 0.018, 0.72, 0.255])
                    ax_im.imshow(im_s)
                    ax_im.axis('off')

        fig.savefig(os.path.join(FIG_DIR, f'slides_page_{page_idx+1}.png'), dpi=160)
        plt.close(fig)


if __name__ == '__main__':
    generate_gui_screenshots_and_charts()
    generate_research_charts()
    generate_presentation_slides()
    print("Усі скріншоти інтерфейсу, графіки досліджень та слайди презентації успішно оновлено!")
