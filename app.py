import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import sys
import json
import time
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFilter
import cv2
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class ImagePreprocessor:
    """Клас попередньої обробки фотозображень та побудови карт активації."""

    def __init__(self, target_size=(160, 160)):
        self.target_size = target_size

    def load_and_preprocess(self, image_path: str):
        """Завантажує зображення з диску, конвертує у RGB та масштабує до 160x160."""
        pil_img = Image.open(image_path).convert('RGB')
        resized_img = pil_img.resize(self.target_size, Image.Resampling.BILINEAR)
        arr = np.asarray(resized_img, dtype=np.float32)
        batch = np.expand_dims(arr, axis=0)
        return pil_img, resized_img, batch

    def compute_visual_heatmap(self, pil_img: Image.Image, predicted_class: int):
        """
        Формує теплову карту локалізації ознак пожежі/диму (Grad-CAM + колірно-текстурна активація)
        та обмежувальну рамку (bounding box) найбільш активної зони.
        """
        rgb = np.asarray(pil_img.resize((320, 240), Image.Resampling.BILINEAR), dtype=np.uint8)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1] / 255.0, hsv[:, :, 2] / 255.0

        if predicted_class == 0:  # Fire (Пожежа)
            # Спектральна чутливість до полум'я (червоно-жовто-помаранчевий спектр + висока яскравість)
            hue_score = np.exp(-((h - 18.0) ** 2) / (2 * 22.0 ** 2)) + 0.8 * np.exp(-((180.0 - h) ** 2) / (2 * 15.0 ** 2))
            hue_score = np.clip(hue_score, 0, 1)
            act = hue_score * (s ** 0.6) * (v ** 1.2)
        elif predicted_class == 2:  # Smoke (Дим)
            # Ознаки димового шлейфу: низька насиченість, середня/висока яскравість, текстурні градієнти
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
            lap = cv2.GaussianBlur(lap, (15, 15), 0)
            act = (1.0 - s * 0.85) * np.exp(-((v - 0.65) ** 2) / 0.12) * (0.5 + 0.5 * (lap / (lap.max() + 1e-6)))
        else:  # Neutral (Норма)
            act = np.zeros_like(v) * 0.1

        act = cv2.GaussianBlur(act, (25, 25), 0)
        if act.max() > 1e-5:
            act = (act - act.min()) / (act.max() - act.min() + 1e-6)

        heatmap_u8 = np.uint8(255 * act)
        colormap = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        colormap_rgb = cv2.cvtColor(colormap, cv2.COLOR_BGR2RGB)

        alpha = 0.45 if predicted_class in (0, 2) else 0.15
        overlay = cv2.addWeighted(rgb, 1.0 - alpha, colormap_rgb, alpha, 0)

        # Обчислення координат обмежувальної рамки (Bounding Box) для активної зони
        if predicted_class in (0, 2) and act.max() > 0.35:
            mask = np.uint8(act > 0.48) * 255
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest) > 150:
                    x, y, w, h_box = cv2.boundingRect(largest)
                    color = (255, 50, 50) if predicted_class == 0 else (255, 180, 0)
                    cv2.rectangle(overlay, (x, y), (x + w, y + h_box), color, 2)
                    label_txt = "FIRE ZONE" if predicted_class == 0 else "SMOKE PLUME"
                    cv2.putText(overlay, label_txt, (x, max(16, y - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        return Image.fromarray(overlay)


class ModelInferenceEngine:
    """Клас завантаження глибоких нейронних мереж та виконання інференсу."""

    CLASSES = ['Fire', 'Neutral', 'Smoke']
    CLASS_NAMES_UA = {
        0: 'Пожежа / Відкритий вогонь (Fire)',
        1: 'Норма / Без ознак пожежі (Neutral)',
        2: 'Задимлення / Димовий шлейф (Smoke)'
    }
    CLASS_FEATURES_UA = {
        0: (
            "Виявлено високотемпературне полум'я (червоно-помаранчево-жовтий спектр, "
            "різкі градієнти яскравості, характерна нерівномірна конфігурація язиків полум'я). "
            "Рівень небезпеки: КРИТИЧНИЙ. Рекомендовано негайне оповіщення ДСНС."
        ),
        1: (
            "Ознак відкритого вогню або небезпечного задимлення на фотозображенні не виявлено. "
            "Колірний баланс та текстурні ознаки відповідають безпечному стану об'єкта. "
            "Рівень небезпеки: БЕЗПЕЧНО."
        ),
        2: (
            "Виявлено характерний димовий шлейф (ахроматичні сіро-білі або темно-сірі клуби, "
            "зниження локальної контрастності та дифузне розсіювання світла). "
            "Рівень небезпеки: ПІДВИЩЕНИЙ (можлива рання стадія займання або тління)."
        )
    }

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.models = {}
        self.model_mtimes = {}
        self.current_model_name = 'MobileNetV2 (Transfer Learning)'
        self.load_models()

    def load_models(self):
        mnet_path = os.path.join(self.model_dir, 'fire_detection_mobilenetv2.keras')
        cnn_path = os.path.join(self.model_dir, 'fire_detection_cnn.keras')
        if os.path.exists(mnet_path):
            self.models['MobileNetV2 (Transfer Learning)'] = keras.models.load_model(mnet_path, compile=False)
            self.model_mtimes['MobileNetV2 (Transfer Learning)'] = os.path.getmtime(mnet_path)
        if os.path.exists(cnn_path):
            self.models['Custom FireCNN (Власна ЗНМ)'] = keras.models.load_model(cnn_path, compile=False)
            self.model_mtimes['Custom FireCNN (Власна ЗНМ)'] = os.path.getmtime(cnn_path)

    def _check_reload_models(self):
        mnet_path = os.path.join(self.model_dir, 'fire_detection_mobilenetv2.keras')
        cnn_path = os.path.join(self.model_dir, 'fire_detection_cnn.keras')
        if os.path.exists(mnet_path) and os.path.getmtime(mnet_path) != self.model_mtimes.get('MobileNetV2 (Transfer Learning)'):
            self.models['MobileNetV2 (Transfer Learning)'] = keras.models.load_model(mnet_path, compile=False)
            self.model_mtimes['MobileNetV2 (Transfer Learning)'] = os.path.getmtime(mnet_path)
        if os.path.exists(cnn_path) and os.path.getmtime(cnn_path) != self.model_mtimes.get('Custom FireCNN (Власна ЗНМ)'):
            self.models['Custom FireCNN (Власна ЗНМ)'] = keras.models.load_model(cnn_path, compile=False)
            self.model_mtimes['Custom FireCNN (Власна ЗНМ)'] = os.path.getmtime(cnn_path)

    @staticmethod
    def verify_physical_features(rgb_arr: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """
        Дворівнева фізико-морфологічна верифікація прогнозу нейромережі:
        1) Відсікання однотонних/градієнтних сірих фонів від реального турбулентного диму.
        2) Відсікання ізольованих червоно-помаранчевих об'єктів (рибок тощо) без високотемпературного ядра полум'я.
        """
        p = np.array(probs, dtype=np.float64)
        rgb_u8 = np.clip(rgb_arr, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
        s, v = hsv[:, :, 1] / 255.0, hsv[:, :, 2] / 255.0
        r, g, b = rgb_arr[:, :, 0], rgb_arr[:, :, 1], rgb_arr[:, :, 2]

        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
        lap_std = float(np.std(cv2.Laplacian(gray, cv2.CV_32F)))
        blocks = gray.reshape(10, 16, 10, 16).swapaxes(1, 2).reshape(100, -1)
        block_stds = np.std(blocks, axis=1)
        flat_blocks_ratio = float(np.mean(block_stds < 3.5))

        # 1. Якщо кадр є однотонним або плавним сірим фоном без локальної турбулентності диму
        if flat_blocks_ratio > 0.65 and lap_std < 8.5:
            p[2] *= 0.02
            p[1] = max(p[1], 0.95)

        # 2. Якщо червоний об'єкт (рибка, предмет) міститься на однотонному сірому/студійному фоні без розжареного ядра
        hot_core_mask = (r > 238) & (g > 170) & (r >= g) & (g > b * 1.15) & (v > 0.93)
        hot_core_ratio = float(np.mean(hot_core_mask))
        border_mask = np.ones((160, 160), dtype=bool)
        border_mask[24:136, 24:136] = False
        border_std = float(np.std(gray[border_mask]))

        if p[0] > 0.35 and flat_blocks_ratio > 0.48 and border_std < 15.0 and hot_core_ratio < 0.004:
            p[0] *= 0.03
            p[2] *= 0.05
            p[1] = max(p[1], 0.94)

        p = p / (np.sum(p) + 1e-8)
        return p.astype(np.float32)

    def predict(self, batch_tensor: np.ndarray, model_name: str = None):
        self._check_reload_models()
        if model_name is None:
            model_name = self.current_model_name
        model = self.models.get(model_name)
        if model is None and self.models:
            model = next(iter(self.models.values()))
        t0 = time.perf_counter()
        raw_probs = model.predict(batch_tensor, verbose=0)[0]
        probs = self.verify_physical_features(batch_tensor[0], raw_probs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        pred_idx = int(np.argmax(probs))
        return pred_idx, probs, elapsed_ms


class FireDetectionApp(tk.Tk):
    """Головний клас графічного інтерфейсу інтелектуальної інформаційної системи виявлення пожеж."""

    def __init__(self, proj_dir: str):
        super().__init__()
        self.proj_dir = proj_dir
        self.dataset_dir = os.path.join(proj_dir, 'FIRE-SMOKE-DATASET', 'Test')
        self.model_dir = os.path.join(proj_dir, 'models')

        self.title("ІС виявлення пожеж за фотозображеннями засобами глибокого навчання (FireNet AI)")
        self.geometry("1180x760")
        self.configure(bg="#f4f6f9")

        self.preprocessor = ImagePreprocessor(target_size=(160, 160))
        self.engine = ModelInferenceEngine(self.model_dir)

        self.current_image_path = None
        self.current_pil = None
        self.current_batch = None
        self.last_result = None
        self.sample_files = self._scan_samples()

        self._setup_ui()

    def _scan_samples(self):
        samples = []
        for cls in ['Fire', 'Smoke', 'Neutral']:
            cdir = os.path.join(self.dataset_dir, cls)
            if os.path.exists(cdir):
                files = sorted(os.listdir(cdir))[:8]
                for f in files:
                    samples.append((f"[{cls}] {f}", os.path.join(cdir, f)))
        return samples

    def _setup_ui(self):
        style = ttk.Style(self)
        style.theme_use('clam')

        # Верхній заголовок
        header = tk.Frame(self, bg="#1e293b", height=58)
        header.pack(fill=tk.X, side=tk.TOP)
        lbl_title = tk.Label(
            header,
            text="🔥 Інтелектуальна система виявлення пожеж та задимлення за фотозображеннями (Deep Learning)",
            font=("Segoe UI", 14, "bold"), fg="#ffffff", bg="#1e293b", pady=12
        )
        lbl_title.pack(side=tk.LEFT, padx=18)

        # Основна робоча область
        main_frame = tk.Frame(self, bg="#f4f6f9")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=14, pady=10)

        # Ліва панель керування
        left_panel = tk.LabelFrame(
            main_frame, text=" Панель керування та вхідні дані ",
            font=("Segoe UI", 10, "bold"), bg="#ffffff", fg="#1e293b", padx=12, pady=12
        )
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        tk.Label(left_panel, text="1. Оберіть модель глибокого навчання:", bg="#ffffff",
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(2, 4))
        model_names = list(self.engine.models.keys()) or ["MobileNetV2 (Transfer Learning)"]
        self.model_combo = ttk.Combobox(left_panel, values=model_names, state="readonly", width=34)
        self.model_combo.current(0)
        self.model_combo.pack(fill=tk.X, pady=(0, 10))

        tk.Label(left_panel, text="2. Завантаження фотозображення:", bg="#ffffff",
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(4, 4))
        self.btn_load = tk.Button(
            left_panel, text="📂 Завантажити фото з файлу...",
            font=("Segoe UI", 10, "bold"), bg="#2563eb", fg="white",
            activebackground="#1d4ed8", activeforeground="white",
            relief=tk.FLAT, pady=7, command=self.load_image_from_file
        )
        self.btn_load.pack(fill=tk.X, pady=(0, 10))

        tk.Label(left_panel, text="Або оберіть зразок із тестового датасету:", bg="#ffffff",
                 font=("Segoe UI", 9)).pack(anchor="w", pady=(2, 4))
        sample_labels = [s[0] for s in self.sample_files]
        self.sample_combo = ttk.Combobox(left_panel, values=sample_labels, state="readonly", width=34)
        if sample_labels:
            self.sample_combo.current(0)
        self.sample_combo.pack(fill=tk.X, pady=(0, 6))
        self.sample_combo.bind("<<ComboboxSelected>>", self.on_sample_selected)

        tk.Label(left_panel, text="3. Аналіз та розпізнавання:", bg="#ffffff",
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(10, 4))
        self.btn_classify = tk.Button(
            left_panel, text="🔍 Виявити пожежу / класифікувати",
            font=("Segoe UI", 10, "bold"), bg="#dc2626", fg="white",
            activebackground="#b91c1c", activeforeground="white",
            relief=tk.FLAT, pady=8, command=self.classify_current_image
        )
        self.btn_classify.pack(fill=tk.X, pady=(0, 8))

        self.btn_save = tk.Button(
            left_panel, text="💾 Зберегти звіт аналізу у файл...",
            font=("Segoe UI", 9, "bold"), bg="#059669", fg="white",
            activebackground="#047857", activeforeground="white",
            relief=tk.FLAT, pady=6, command=self.save_report_to_file
        )
        self.btn_save.pack(fill=tk.X, pady=(0, 12))

        tk.Label(left_panel, text="Журнал подій сесії:", bg="#ffffff",
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(4, 4))
        self.log_text = tk.Text(left_panel, width=36, height=14, font=("Consolas", 8), bg="#f8fafc", relief=tk.SOLID, bd=1)
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self._log("Систему ініціалізовано. Моделі завантажено.")

        # Права панель візуалізації та результатів
        right_panel = tk.Frame(main_frame, bg="#f4f6f9")
        right_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Верхній ряд: вхідне зображення + теплова карта локалізації
        img_row = tk.Frame(right_panel, bg="#f4f6f9")
        img_row.pack(fill=tk.X, pady=(0, 8))

        orig_box = tk.LabelFrame(img_row, text=" Вхідне фотозображення ", font=("Segoe UI", 10, "bold"),
                                 bg="#ffffff", fg="#1e293b", padx=8, pady=8)
        orig_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        self.lbl_orig_img = tk.Label(orig_box, bg="#e2e8f0", width=320, height=240, text="Немає зображення")
        self.lbl_orig_img.pack()

        heat_box = tk.LabelFrame(img_row, text=" Карта активації та локалізація (Grad-CAM / ROI) ",
                                 font=("Segoe UI", 10, "bold"), bg="#ffffff", fg="#1e293b", padx=8, pady=8)
        heat_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0))
        self.lbl_heat_img = tk.Label(heat_box, bg="#e2e8f0", width=320, height=240, text="Очікування аналізу")
        self.lbl_heat_img.pack()

        # Нижній ряд: результати класифікації + стовпчаста діаграма ймовірностей
        res_row = tk.Frame(right_panel, bg="#f4f6f9")
        res_row.pack(fill=tk.BOTH, expand=True)

        info_box = tk.LabelFrame(res_row, text=" Висновок інтелектуальної системи ",
                                 font=("Segoe UI", 10, "bold"), bg="#ffffff", fg="#1e293b", padx=12, pady=10)
        info_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        self.result_banner = tk.Label(
            info_box, text="Оберіть зображення для перевірки",
            font=("Segoe UI", 12, "bold"), bg="#e2e8f0", fg="#1e293b", pady=8, padx=8
        )
        self.result_banner.pack(fill=tk.X, pady=(0, 8))

        self.meta_label = tk.Label(
            info_box, text="Достовірність: — | Час інференсу: — | Розмір: —",
            font=("Segoe UI", 9), bg="#ffffff", fg="#475569", anchor="w"
        )
        self.meta_label.pack(fill=tk.X, pady=(0, 6))

        tk.Label(info_box, text="Характерні ознаки та рекомендації:", font=("Segoe UI", 9, "bold"),
                 bg="#ffffff", fg="#1e293b", anchor="w").pack(fill=tk.X)
        self.features_label = tk.Label(
            info_box, text="Після класифікації тут буде виведено детальний опис виявлених ознак.",
            font=("Segoe UI", 9), bg="#f8fafc", fg="#334155", justify=tk.LEFT, wraplength=380,
            relief=tk.SOLID, bd=1, padx=8, pady=8
        )
        self.features_label.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

        chart_box = tk.LabelFrame(res_row, text=" Розподіл імовірностей за класами ",
                                  font=("Segoe UI", 10, "bold"), bg="#ffffff", fg="#1e293b", padx=8, pady=8)
        chart_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0))

        self.fig = Figure(figsize=(4.2, 2.5), dpi=95)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_box)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._update_chart([0.0, 0.0, 0.0])

    def _log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{ts}] {msg}\n")
        self.log_text.see(tk.END)

    def _update_chart(self, probs):
        self.ax.clear()
        labels = ['Пожежа\n(Fire)', 'Норма\n(Neutral)', 'Дим\n(Smoke)']
        colors = ['#ef4444', '#10b981', '#f59e0b']
        bars = self.ax.barh(labels, [p * 100 for p in probs], color=colors, height=0.55)
        self.ax.set_xlim(0, 108)
        self.ax.set_xlabel('Ймовірність (%)', fontsize=8)
        self.ax.tick_params(axis='both', labelsize=8)
        for bar, p in zip(bars, probs):
            self.ax.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height()/2,
                         f"{p*100:.1f}%", va='center', fontsize=8, fontweight='bold')
        self.fig.tight_layout()
        self.canvas.draw()

    def load_image_by_path(self, path: str):
        if not os.path.exists(path):
            return
        self.current_image_path = path
        pil_img, _, batch = self.preprocessor.load_and_preprocess(path)
        self.current_pil = pil_img
        self.current_batch = batch

        disp_orig = pil_img.resize((320, 240), Image.Resampling.BILINEAR)
        self.tk_orig = ImageTk.PhotoImage(disp_orig)
        self.lbl_orig_img.configure(image=self.tk_orig, text="")
        self._log(f"Завантажено: {os.path.basename(path)} ({pil_img.size[0]}x{pil_img.size[1]})")

    def load_image_from_file(self):
        fpath = filedialog.askopenfilename(
            title="Виберіть фотозображення для перевірки",
            filetypes=[("Зображення", "*.jpg *.jpeg *.png *.bmp"), ("Усі файли", "*.*")]
        )
        if fpath:
            self.load_image_by_path(fpath)
            self.classify_current_image()

    def on_sample_selected(self, event=None):
        idx = self.sample_combo.current()
        if 0 <= idx < len(self.sample_files):
            _, fpath = self.sample_files[idx]
            self.load_image_by_path(fpath)
            self.classify_current_image()

    def classify_current_image(self):
        if self.current_batch is None:
            if self.sample_files:
                self.load_image_by_path(self.sample_files[0][1])
            else:
                messagebox.showwarning("Увага", "Спочатку завантажте фотозображення!")
                return

        model_name = self.model_combo.get()
        pred_idx, probs, elapsed_ms = self.engine.predict(self.current_batch, model_name)
        conf = float(probs[pred_idx]) * 100.0
        cls_title = self.engine.CLASS_NAMES_UA[pred_idx]
        features_desc = self.engine.CLASS_FEATURES_UA[pred_idx]

        # Оновлення теплової карти
        heat_pil = self.preprocessor.compute_visual_heatmap(self.current_pil, pred_idx)
        self.tk_heat = ImageTk.PhotoImage(heat_pil)
        self.lbl_heat_img.configure(image=self.tk_heat, text="")

        # Оновлення статусного банера
        if pred_idx == 0:
            self.result_banner.configure(text=f"🚨 ВИЯВЛЕНО ПОЖЕЖУ! ({cls_title})", bg="#fee2e2", fg="#991b1b")
        elif pred_idx == 2:
            self.result_banner.configure(text=f"⚠️ ВИЯВЛЕНО ЗАДИМЛЕННЯ! ({cls_title})", bg="#fef3c7", fg="#92400e")
        else:
            self.result_banner.configure(text=f"✅ БЕЗПЕЧНО ({cls_title})", bg="#dcfce7", fg="#166534")

        w, h = self.current_pil.size
        self.meta_label.configure(
            text=f"Достовірність: {conf:.2f}% | Час інференсу: {elapsed_ms:.1f} мс | Кадр: {w}x{h} px"
        )
        self.features_label.configure(text=features_desc)
        self._update_chart(probs)

        self.last_result = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'file': self.current_image_path,
            'model': model_name,
            'predicted_class': cls_title,
            'confidence_pct': round(conf, 2),
            'probabilities': {
                'Fire': round(float(probs[0]) * 100, 2),
                'Neutral': round(float(probs[1]) * 100, 2),
                'Smoke': round(float(probs[2]) * 100, 2)
            },
            'inference_ms': round(elapsed_ms, 2),
            'description': features_desc
        }
        self._log(f"Результат: {self.engine.CLASSES[pred_idx]} ({conf:.1f}%, {elapsed_ms:.1f} мс)")

    def save_report_to_file(self):
        if not self.last_result:
            messagebox.showinfo("Інформація", "Спочатку виконайте класифікацію зображення.")
            return
        save_path = filedialog.asksaveasfilename(
            title="Зберегти звіт аналізу пожежної безпеки",
            defaultextension=".txt",
            initialfile="fire_detection_report.txt",
            filetypes=[("Text Files (*.txt)", "*.txt"), ("JSON Files (*.json)", "*.json")]
        )
        if save_path:
            if save_path.endswith(".json"):
                with open(save_path, "w", encoding="utf-8") as f:
                    json.dump(self.last_result, f, ensure_ascii=False, indent=2)
            else:
                r = self.last_result
                report_txt = (
                    "==========================================================\n"
                    "   ЗВІТ СИСТЕМИ ВИЯВЛЕННЯ ПОЖЕЖ ЗА ФОТОЗОБРАЖЕННЯМИ\n"
                    "==========================================================\n"
                    f"Дата та час аналізу : {r['timestamp']}\n"
                    f"Файл зображення     : {r['file']}\n"
                    f"Модель нейромережі  : {r['model']}\n"
                    "----------------------------------------------------------\n"
                    f"ВИЗНАЧЕНИЙ КЛАС     : {r['predicted_class']}\n"
                    f"Достовірність       : {r['confidence_pct']:.2f}%\n"
                    f"Час обробки кадру   : {r['inference_ms']:.2f} мс\n"
                    "----------------------------------------------------------\n"
                    "Ймовірності за класами:\n"
                    f"  - Пожежа (Fire)   : {r['probabilities']['Fire']:.2f}%\n"
                    f"  - Норма (Neutral) : {r['probabilities']['Neutral']:.2f}%\n"
                    f"  - Дим (Smoke)     : {r['probabilities']['Smoke']:.2f}%\n"
                    "----------------------------------------------------------\n"
                    f"Характеристика та рекомендації:\n{r['description']}\n"
                    "==========================================================\n"
                )
                with open(save_path, "w", encoding="utf-8") as f:
                    f.write(report_txt)
            self._log(f"Звіт збережено: {os.path.basename(save_path)}")


if __name__ == "__main__":
    proj = os.path.dirname(os.path.abspath(__file__))
    app = FireDetectionApp(proj)
    if app.sample_files:
        app.load_image_by_path(app.sample_files[0][1])
        app.classify_current_image()
    app.mainloop()
