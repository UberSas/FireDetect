import os
import json
import time
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_fscore_support, accuracy_score
)

np.random.seed(42)
tf.random.set_seed(42)

PROJ_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET1_DIR = os.path.join(PROJ_DIR, 'FIRE-SMOKE-DATASET')
DATASET2_DIR = os.path.join(PROJ_DIR, 'CAIR-Dataset')
MODEL_DIR = os.path.join(PROJ_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = (160, 160)
CLASSES = ['Fire', 'Neutral', 'Smoke']

def load_dataset_folder(split_dir, classes, img_size=IMG_SIZE):
    X, y, paths = [], [], []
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
                    arr = np.asarray(im, dtype=np.float32)
                    X.append(arr)
                    y.append(idx)
                    paths.append(fpath)
            except Exception as e:
                print(f"Skipping {fpath}: {e}")
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), paths

print("1. Завантаження датасету FIRE-SMOKE-DATASET...", flush=True)
t0 = time.time()
X_train_raw, y_train_raw, train_paths = load_dataset_folder(os.path.join(DATASET1_DIR, 'Train'), CLASSES)
X_test_raw, y_test_raw, test_paths = load_dataset_folder(os.path.join(DATASET1_DIR, 'Test'), CLASSES)
print(f"Завантажено Train: {X_train_raw.shape}, Test: {X_test_raw.shape} за {time.time()-t0:.1f} с", flush=True)

perm = np.random.permutation(len(X_train_raw))
X_train_raw = X_train_raw[perm]
y_train_raw = y_train_raw[perm]

val_count = int(0.15 * len(X_train_raw))
X_val = X_train_raw[:val_count]
y_val = y_train_raw[:val_count]
X_train = X_train_raw[val_count:]
y_train = y_train_raw[val_count:]

print("2. Завантаження датасету CAIR-Dataset...", flush=True)
X_cair, y_cair = [], []
for folder_name, label_idx in [('Fire images', 0), ('Normal Images 1', 1)]:
    fdir = os.path.join(DATASET2_DIR, folder_name)
    if os.path.exists(fdir):
        for fname in sorted(os.listdir(fdir)):
            fpath = os.path.join(fdir, fname)
            try:
                with Image.open(fpath) as im:
                    im = im.convert('RGB').resize(IMG_SIZE, Image.Resampling.BILINEAR)
                    X_cair.append(np.asarray(im, dtype=np.float32))
                    y_cair.append(label_idx)
            except Exception:
                pass
X_cair = np.array(X_cair, dtype=np.float32)
y_cair = np.array(y_cair, dtype=np.int32)
print(f"Завантажено CAIR-Dataset: {X_cair.shape}", flush=True)

# 3. Навчання Моделі 1: Custom FireCNN (з швидким першим згортковим кроком strides=2)
print("\n3. Навчання Моделі 1: Власна згорткова нейронна мережа (Custom FireCNN)...", flush=True)
cnn_model = keras.Sequential([
    layers.Input(shape=(160, 160, 3)),
    layers.Rescaling(1./255),
    layers.Conv2D(32, (3, 3), strides=2, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.SeparableConv2D(64, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.SeparableConv2D(128, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.SeparableConv2D(128, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dense(3, activation='softmax')
], name="Custom_FireCNN")

cnn_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1.5e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

t_cnn = time.time()
hist_cnn = cnn_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=64,
    verbose=2
)
cnn_train_time = time.time() - t_cnn
cnn_probs = cnn_model.predict(X_test_raw, batch_size=64, verbose=0)
cnn_preds = np.argmax(cnn_probs, axis=1)
cnn_acc = accuracy_score(y_test_raw, cnn_preds)
print(f"Custom FireCNN Test Accuracy: {cnn_acc:.4f} (час навчання: {cnn_train_time:.1f} с)", flush=True)
cnn_model.save(os.path.join(MODEL_DIR, 'fire_detection_cnn.keras'))

# 4. Навчання Моделі 2: MobileNetV2 Transfer Learning (швидке виділення ознак + навчання класифікатора)
print("\n4. Навчання Моделі 2: MobileNetV2 (Transfer Learning)...", flush=True)
t_mnet = time.time()
base_model = keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

feat_extractor = keras.Sequential([
    layers.Input(shape=(160, 160, 3)),
    layers.Rescaling(1./127.5, offset=-1.0),
    base_model,
    layers.GlobalAveragePooling2D()
], name="MobileNetV2_FeatureExtractor")

print("Виділення глибинних ознак MobileNetV2...", flush=True)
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

hist_mnet = head_model.fit(
    F_train, y_train,
    validation_data=(F_val, y_val),
    epochs=15,
    batch_size=64,
    verbose=2
)
mnet_train_time = time.time() - t_mnet

# Об'єднуємо у єдину наскрізну модель MobileNetV2 для інференсу з сирих зображень
full_inputs = keras.Input(shape=(160, 160, 3), name="input_image")
full_feats = feat_extractor(full_inputs)
full_outputs = head_model(full_feats)
mobilenet_model = keras.Model(full_inputs, full_outputs, name="FireNet_MobileNetV2")
mobilenet_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
mobilenet_model.save(os.path.join(MODEL_DIR, 'fire_detection_mobilenetv2.keras'))

mnet_probs = head_model.predict(F_test, batch_size=64, verbose=0)
mnet_preds = np.argmax(mnet_probs, axis=1)
mnet_acc = accuracy_score(y_test_raw, mnet_preds)
print(f"MobileNetV2 Test Accuracy: {mnet_acc:.4f} (час навчання: {mnet_train_time:.1f} с)", flush=True)

# Оцінка на крос-датасеті CAIR
F_cair = feat_extractor.predict(X_cair, batch_size=128, verbose=0)
cair_probs = head_model.predict(F_cair, batch_size=64, verbose=0)
cair_pred_binary = np.where(cair_probs[:, 1] > 0.5, 1, 0)
cair_acc = accuracy_score(y_cair, cair_pred_binary)
print(f"CAIR Cross-Dataset Accuracy (MobileNetV2): {cair_acc:.4f}", flush=True)

prec_cnn, rec_cnn, f1_cnn, _ = precision_recall_fscore_support(y_test_raw, cnn_preds, average='macro')
prec_mnet, rec_mnet, f1_mnet, _ = precision_recall_fscore_support(y_test_raw, mnet_preds, average='macro')
cls_rep_mnet = classification_report(y_test_raw, mnet_preds, target_names=CLASSES, output_dict=True)
cls_rep_cnn = classification_report(y_test_raw, cnn_preds, target_names=CLASSES, output_dict=True)
cm_mnet = confusion_matrix(y_test_raw, mnet_preds).tolist()
cm_cnn = confusion_matrix(y_test_raw, cnn_preds).tolist()

# ROC AUC для кожного класу (MobileNetV2 та Custom CNN)
roc_data = {}
for i, cls_name in enumerate(CLASSES):
    y_true_bin = (y_test_raw == i).astype(int)
    fpr_m, tpr_m, _ = roc_curve(y_true_bin, mnet_probs[:, i])
    fpr_c, tpr_c, _ = roc_curve(y_true_bin, cnn_probs[:, i])
    roc_data[cls_name] = {
        'mobilenetv2_auc': float(auc(fpr_m, tpr_m)),
        'custom_cnn_auc': float(auc(fpr_c, tpr_c)),
        'fpr_m': fpr_m.tolist(),
        'tpr_m': tpr_m.tolist(),
        'fpr_c': fpr_c.tolist(),
        'tpr_c': tpr_c.tolist()
    }

metrics_data = {
    'dataset1': {
        'name': 'DeepQuestAI Fire-Smoke-Dataset',
        'total_images': int(len(X_train_raw) + len(X_test_raw)),
        'train_images': int(len(X_train)),
        'val_images': int(len(X_val)),
        'test_images': int(len(X_test_raw)),
        'classes': CLASSES
    },
    'dataset2': {
        'name': 'CAIR Fire-Detection-Image-Dataset',
        'total_images': int(len(X_cair)),
        'fire_images': int(np.sum(y_cair == 0)),
        'normal_images': int(np.sum(y_cair == 1)),
        'cross_dataset_accuracy': float(cair_acc)
    },
    'custom_cnn': {
        'accuracy': float(cnn_acc),
        'precision_macro': float(prec_cnn),
        'recall_macro': float(rec_cnn),
        'f1_macro': float(f1_cnn),
        'train_time_sec': float(cnn_train_time),
        'confusion_matrix': cm_cnn,
        'classification_report': cls_rep_cnn,
        'history': {k: [float(v) for v in vals] for k, vals in hist_cnn.history.items()}
    },
    'mobilenetv2': {
        'accuracy': float(mnet_acc),
        'precision_macro': float(prec_mnet),
        'recall_macro': float(rec_mnet),
        'f1_macro': float(f1_mnet),
        'train_time_sec': float(mnet_train_time),
        'confusion_matrix': cm_mnet,
        'classification_report': cls_rep_mnet,
        'history': {k: [float(v) for v in vals] for k, vals in hist_mnet.history.items()}
    },
    'roc_data': roc_data
}

with open(os.path.join(PROJ_DIR, 'training_metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(metrics_data, f, ensure_ascii=False, indent=2)

print("Метрики успішно збережено у training_metrics.json!", flush=True)
