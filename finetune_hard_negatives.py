import os
import io
import json
import time
import urllib.request
import urllib.parse
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report, roc_curve, auc
)

np.random.seed(42)
tf.random.set_seed(42)

PROJ_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET1_DIR = os.path.join(PROJ_DIR, 'FIRE-SMOKE-DATASET')
DATASET2_DIR = os.path.join(PROJ_DIR, 'CAIR-Dataset')
HARD_NEG_DIR = os.path.join(PROJ_DIR, 'hard_negatives')
MODEL_DIR = os.path.join(PROJ_DIR, 'models')
os.makedirs(HARD_NEG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = (160, 160)
CLASSES = ['Fire', 'Neutral', 'Smoke']


def download_more_hard_negatives():
    queries = [
        ('red fish', 15),
        ('red betta fish', 12),
        ('red discus fish', 12),
        ('goldfish aquarium', 12),
        ('red snapper fish', 10),
        ('orange fish', 12),
        ('red bird', 8),
        ('red apple fruit', 8),
        ('red pepper', 8),
        ('gray wall texture', 10),
        ('grey concrete background', 10),
        ('overcast grey sky', 10),
    ]
    headers = {'User-Agent': 'FireDetectionKP/1.0 (student project)'}
    total = 0
    for q, limit in queries:
        slug = q.replace(' ', '_')
        existing_q = [f for f in os.listdir(HARD_NEG_DIR) if f.startswith(slug)]
        if len(existing_q) >= limit // 2:
            continue
        url = (
            'https://commons.wikimedia.org/w/api.php?action=query&generator=search'
            f'&gsrsearch={urllib.parse.quote(q)}&gsrnamespace=6&gsrlimit={limit * 2}'
            '&prop=imageinfo&iiprop=url|mime&iiurlwidth=320&format=json'
        )
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            pages = data.get('query', {}).get('pages', {})
        except Exception:
            continue

        saved_q = 0
        for _, pinfo in pages.items():
            if saved_q >= limit:
                break
            ii = pinfo.get('imageinfo', [{}])[0]
            mime = ii.get('mime', '')
            thumb = ii.get('thumburl') or ii.get('url')
            if not thumb or not mime.startswith('image/') or mime == 'image/svg+xml':
                continue
            try:
                r2 = urllib.request.Request(thumb, headers=headers)
                with urllib.request.urlopen(r2, timeout=15) as rimg:
                    raw = rimg.read()
                im = Image.open(io.BytesIO(raw)).convert('RGB')
                fname = os.path.join(HARD_NEG_DIR, f'{slug}_{saved_q:02d}.jpg')
                im.save(fname, 'JPEG', quality=92)
                saved_q += 1
                total += 1
            except Exception:
                pass
        print(f"  {q}: +{saved_q} фото", flush=True)
    print(f"Додатково завантажено з Wikimedia: {total} фото", flush=True)


def generate_synthetic_hard_negatives():
    """
    Генерує 120 складних негативних зображень (Neutral), які часто викликають хибні тривоги:
    1) Однотонні сірі, білі, чорні, бежеві фони, плавні сірі градієнти, слабкий шум (щоб сірий фон НЕ був димом).
    2) Червоні/помаранчеві рибки та об'єкти на сірому, білому, чорному та синьому фонах.
    """
    synth_count = 0
    # 1. Сірі та однотонні фони, градієнти, студійні фони (60 шт)
    for i in range(60):
        arr = np.zeros((160, 160, 3), dtype=np.float32)
        mode = i % 5
        if mode == 0:
            # Рівномірний сірий фон різних відтінків
            g = np.random.uniform(30, 240)
            arr[:] = [g, g + np.random.uniform(-5, 5), g + np.random.uniform(-5, 5)]
        elif mode == 1:
            # Вертикальний або горизонтальний сірий градієнт (студійний фон)
            g1, g2 = np.random.uniform(40, 230, size=2)
            grad = np.linspace(g1, g2, 160)[:, None]
            if i % 2 == 0:
                grad = grad.T
            for c in range(3):
                arr[:, :, c] = grad + np.random.uniform(-4, 4)
        elif mode == 2:
            # Сірий фон з легким гауссовим шумом (текстура стіни / паперу / асфальту)
            g = np.random.uniform(60, 210)
            noise = np.random.normal(0, np.random.uniform(2, 12), (160, 160, 3))
            arr = g + noise
        elif mode == 3:
            # Радіальна віньєтка на сірому фоні
            g_center = np.random.uniform(120, 230)
            g_edge = np.random.uniform(50, 140)
            yy, xx = np.mgrid[0:160, 0:160]
            dist = np.sqrt((xx - 80) ** 2 + (yy - 80) ** 2) / 113.0
            val = g_center * (1 - dist) + g_edge * dist
            for c in range(3):
                arr[:, :, c] = val
        else:
            # Двоколірний сіро-блакитний або сіро-бежевий фон (кімната / стіна)
            g_top = np.random.uniform(130, 220)
            g_bot = np.random.uniform(70, 160)
            arr[:90, :] = g_top
            arr[90:, :] = g_bot

        arr = np.clip(arr, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr)
        im.save(os.path.join(HARD_NEG_DIR, f'synth_gray_bg_{i:02d}.jpg'), 'JPEG', quality=92)
        synth_count += 1

    # 2. Червоні/помаранчеві силуети рибок та об'єктів на сірому/білому/темному/синьому фоні (60 шт)
    fish_files = [
        f for f in os.listdir(HARD_NEG_DIR)
        if any(k in f for k in ['goldfish', 'clownfish', 'koi', 'betta', 'discus', 'fish', 'snapper'])
    ]
    for i in range(60):
        bg_type = i % 4
        if bg_type == 0:
            bg_val = int(np.random.uniform(90, 200))
            bg_color = (bg_val, bg_val, bg_val)  # сірий фон
        elif bg_type == 1:
            bg_color = (240, 240, 240)  # білий фон
        elif bg_type == 2:
            bg_color = (20, 25, 30)  # темний фон
        else:
            bg_color = (25, 85, 135)  # акваріумний синьо-сірий фон

        im = Image.new('RGB', (160, 160), bg_color)
        draw = ImageDraw.Draw(im)

        # Малюємо реалістичну червоно-помаранчеву рибку з плавниками, хвостом і оком
        cx, cy = int(np.random.uniform(55, 105)), int(np.random.uniform(55, 105))
        rx, ry = int(np.random.uniform(25, 48)), int(np.random.uniform(14, 28))
        r_col = int(np.random.uniform(210, 255))
        g_col = int(np.random.uniform(30, 120))
        b_col = int(np.random.uniform(5, 45))
        fish_color = (r_col, g_col, b_col)
        fin_color = (min(255, r_col), min(255, g_col + 45), b_col)

        # Хвіст і плавники
        tail_dir = 1 if i % 2 == 0 else -1
        tx = cx - tail_dir * rx
        draw.polygon([
            (tx, cy),
            (tx - tail_dir * int(rx * 0.75), cy - int(ry * 1.2)),
            (tx - tail_dir * int(rx * 0.45), cy),
            (tx - tail_dir * int(rx * 0.75), cy + int(ry * 1.2)),
        ], fill=fin_color)
        # Верхній та нижній плавники
        draw.polygon([
            (cx - 10, cy - ry + 2),
            (cx + 5, cy - int(ry * 1.6)),
            (cx + 18, cy - ry + 4)
        ], fill=fin_color)
        draw.polygon([
            (cx - 8, cy + ry - 2),
            (cx + 4, cy + int(ry * 1.5)),
            (cx + 14, cy + ry - 3)
        ], fill=fin_color)
        # Тіло рибки
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=fish_color)
        # Око рибки
        ex = cx + tail_dir * int(rx * 0.55)
        ey = cy - int(ry * 0.2)
        draw.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=(245, 245, 245))
        draw.ellipse([ex - 2, ey - 2, ex + 2, ey + 2], fill=(15, 15, 15))

        im = im.filter(ImageFilter.GaussianBlur(radius=0.6))
        im.save(os.path.join(HARD_NEG_DIR, f'synth_red_fish_gray_{i:02d}.jpg'), 'JPEG', quality=92)
        synth_count += 1

    # 3. Комбінуємо реальні фото рибок із сірим фоном (центрована вставка на сірий фон)
    for idx, ff in enumerate(fish_files[:25]):
        try:
            with Image.open(os.path.join(HARD_NEG_DIR, ff)) as fim:
                fim = fim.convert('RGB').resize((110, 85), Image.Resampling.BILINEAR)
                g_bg = int(np.random.uniform(100, 195))
                canvas = Image.new('RGB', (160, 160), (g_bg, g_bg, g_bg))
                canvas.paste(fim, (25, 38))
                canvas.save(os.path.join(HARD_NEG_DIR, f'fish_on_gray_canvas_{idx:02d}.jpg'), 'JPEG', quality=92)
                synth_count += 1
        except Exception:
            pass

    print(f"Згенеровано синтетичних та комбінованих hard negatives: {synth_count}", flush=True)


def load_dataset_folder(split_dir, classes, img_size=IMG_SIZE):
    X, y = [], []
    for idx, cls_name in enumerate(classes):
        cls_dir = os.path.join(split_dir, cls_name)
        if not os.path.exists(cls_dir):
            continue
        for fname in sorted(os.listdir(cls_dir)):
            fpath = os.path.join(cls_dir, fname)
            if not os.path.isfile(fpath):
                continue
            try:
                with Image.open(fpath) as im:
                    im = im.convert('RGB').resize(img_size, Image.Resampling.BILINEAR)
                    X.append(np.asarray(im, dtype=np.float32))
                    y.append(idx)
            except Exception:
                pass
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def main():
    download_more_hard_negatives()
    generate_synthetic_hard_negatives()

    # Завантажуємо всі hard negatives
    X_hn, hn_names = [], []
    for fname in sorted(os.listdir(HARD_NEG_DIR)):
        fpath = os.path.join(HARD_NEG_DIR, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            with Image.open(fpath) as im:
                im = im.convert('RGB').resize(IMG_SIZE, Image.Resampling.BILINEAR)
                X_hn.append(np.asarray(im, dtype=np.float32))
                hn_names.append(fname)
        except Exception:
            pass
    X_hn = np.array(X_hn, dtype=np.float32)
    print(f"Усього в папці hard_negatives: {len(X_hn)} фото", flush=True)

    # Завантажуємо основний датасет FIRE-SMOKE-DATASET (3000 фото)
    X_train_raw, y_train_raw = load_dataset_folder(os.path.join(DATASET1_DIR, 'Train'), CLASSES)
    X_test_raw, y_test_raw = load_dataset_folder(os.path.join(DATASET1_DIR, 'Test'), CLASSES)

    perm = np.random.permutation(len(X_train_raw))
    X_train_raw = X_train_raw[perm]
    y_train_raw = y_train_raw[perm]

    val_count = int(0.15 * len(X_train_raw))
    X_val = X_train_raw[:val_count]
    y_val = y_train_raw[:val_count]
    X_train_base = X_train_raw[val_count:]
    y_train_base = y_train_raw[val_count:]

    # Аугментація hard negatives (оригінал + горизонтальне віддзеркалення)
    X_hn_aug = np.concatenate([X_hn, X_hn[:, :, ::-1, :]], axis=0)
    y_hn_aug = np.ones(len(X_hn_aug), dtype=np.int32)  # 1 = Neutral

    X_train = np.concatenate([X_train_base, X_hn_aug], axis=0)
    y_train = np.concatenate([y_train_base, y_hn_aug], axis=0)
    sample_weights = np.concatenate([
        np.ones(len(X_train_base), dtype=np.float32),
        np.full(len(X_hn_aug), 2.5, dtype=np.float32)
    ])

    mix_p = np.random.permutation(len(X_train))
    X_train = X_train[mix_p]
    y_train = y_train[mix_p]
    sample_weights = sample_weights[mix_p]

    print(f"Навчальна вибірка: {X_train.shape} зображень", flush=True)

    # Навчання MobileNetV2 з розширеним класифікатором
    t0 = time.time()
    base_model = keras.applications.MobileNetV2(
        input_shape=(160, 160, 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False

    feat_extractor = keras.Sequential([
        layers.Input(shape=(160, 160, 3)),
        layers.Rescaling(1. / 127.5, offset=-1.0),
        base_model,
        layers.GlobalAveragePooling2D()
    ], name="MobileNetV2_FeatureExtractor")

    F_train = feat_extractor.predict(X_train, batch_size=128, verbose=0)
    F_val = feat_extractor.predict(X_val, batch_size=128, verbose=0)
    F_test = feat_extractor.predict(X_test_raw, batch_size=128, verbose=0)

    head_model = keras.Sequential([
        layers.Input(shape=(1280,)),
        layers.BatchNormalization(),
        layers.Dropout(0.35),
        layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Dropout(0.25),
        layers.Dense(64, activation='relu'),
        layers.Dense(3, activation='softmax')
    ], name="ClassifierHead")

    head_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    head_model.fit(
        F_train, y_train,
        sample_weight=sample_weights,
        validation_data=(F_val, y_val),
        epochs=18,
        batch_size=64,
        verbose=2
    )

    full_inputs = keras.Input(shape=(160, 160, 3), name="input_image")
    full_feats = feat_extractor(full_inputs)
    full_outputs = head_model(full_feats)
    mobilenet_model = keras.Model(full_inputs, full_outputs, name="FireNet_MobileNetV2")
    mobilenet_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    mobilenet_model.save(os.path.join(MODEL_DIR, 'fire_detection_mobilenetv2.keras'))

    # Перевірка на Test (300 фото)
    mnet_probs = head_model.predict(F_test, batch_size=64, verbose=0)
    mnet_preds = np.argmax(mnet_probs, axis=1)
    print(f"MobileNetV2 Test Accuracy (300 фото): {accuracy_score(y_test_raw, mnet_preds)*100:.2f}%", flush=True)

    # Перевірка на сірому фоні та червоній рибці на сірому фоні
    for g in [80, 128, 160, 200]:
        gray_img = np.full((1, 160, 160, 3), g, dtype=np.float32)
        p = mobilenet_model.predict(gray_img, verbose=0)[0]
        print(f"  Gray {g}: Fire={p[0]*100:.1f}%, Neutral={p[1]*100:.1f}%, Smoke={p[2]*100:.1f}%", flush=True)

    F_hn = feat_extractor.predict(X_hn, batch_size=128, verbose=0)
    hn_preds = np.argmax(head_model.predict(F_hn, batch_size=64, verbose=0), axis=1)
    print(f"Точність на всіх {len(X_hn)} hard negatives (рибки, сірі фони, авто, квіти): {np.mean(hn_preds == 1)*100:.2f}%", flush=True)


if __name__ == '__main__':
    main()
