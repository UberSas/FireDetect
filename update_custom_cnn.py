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

PROJ_DIR = r'C:\Users\адмін\.gemini\antigravity\scratch\fire_detection_kp'
DATASET1_DIR = os.path.join(PROJ_DIR, 'FIRE-SMOKE-DATASET')
MODEL_DIR = os.path.join(PROJ_DIR, 'models')
IMG_SIZE = (160, 160)
CLASSES = ['Fire', 'Neutral', 'Smoke']

def load_dataset_folder(split_dir, classes, img_size=IMG_SIZE):
    X, y = [], []
    for idx, cls_name in enumerate(classes):
        cls_dir = os.path.join(split_dir, cls_name)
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

X_train_raw, y_train_raw = load_dataset_folder(os.path.join(DATASET1_DIR, 'Train'), CLASSES)
X_test_raw, y_test_raw = load_dataset_folder(os.path.join(DATASET1_DIR, 'Test'), CLASSES)

perm = np.random.permutation(len(X_train_raw))
X_train_raw = X_train_raw[perm]
y_train_raw = y_train_raw[perm]

val_count = int(0.15 * len(X_train_raw))
X_val, y_val = X_train_raw[:val_count], y_train_raw[:val_count]
X_train, y_train = X_train_raw[val_count:], y_train_raw[val_count:]

cnn_model = keras.Sequential([
    layers.Input(shape=(160, 160, 3)),
    layers.Rescaling(1./255),
    layers.Conv2D(32, (3, 3), strides=2, padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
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

t0 = time.time()
hist_cnn = cnn_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=64,
    verbose=2
)
cnn_train_time = time.time() - t0
cnn_probs = cnn_model.predict(X_test_raw, batch_size=64, verbose=0)
cnn_preds = np.argmax(cnn_probs, axis=1)
cnn_acc = accuracy_score(y_test_raw, cnn_preds)
print(f"Updated Custom FireCNN Test Accuracy: {cnn_acc:.4f} ({cnn_train_time:.1f}s)")
cnn_model.save(os.path.join(MODEL_DIR, 'fire_detection_cnn.keras'))

prec_cnn, rec_cnn, f1_cnn, _ = precision_recall_fscore_support(y_test_raw, cnn_preds, average='macro')
cls_rep_cnn = classification_report(y_test_raw, cnn_preds, target_names=CLASSES, output_dict=True)
cm_cnn = confusion_matrix(y_test_raw, cnn_preds).tolist()

metrics_path = os.path.join(PROJ_DIR, 'training_metrics.json')
with open(metrics_path, 'r', encoding='utf-8') as f:
    metrics_data = json.load(f)

metrics_data['custom_cnn'] = {
    'accuracy': float(cnn_acc),
    'precision_macro': float(prec_cnn),
    'recall_macro': float(rec_cnn),
    'f1_macro': float(f1_cnn),
    'train_time_sec': float(cnn_train_time),
    'confusion_matrix': cm_cnn,
    'classification_report': cls_rep_cnn,
    'history': {k: [float(v) for v in vals] for k, vals in hist_cnn.history.items()}
}

for i, cls_name in enumerate(CLASSES):
    y_true_bin = (y_test_raw == i).astype(int)
    fpr_c, tpr_c, _ = roc_curve(y_true_bin, cnn_probs[:, i])
    metrics_data['roc_data'][cls_name]['custom_cnn_auc'] = float(auc(fpr_c, tpr_c))
    metrics_data['roc_data'][cls_name]['fpr_c'] = fpr_c.tolist()
    metrics_data['roc_data'][cls_name]['tpr_c'] = tpr_c.tolist()

with open(metrics_path, 'w', encoding='utf-8') as f:
    json.dump(metrics_data, f, ensure_ascii=False, indent=2)
print("Saved updated training_metrics.json!")
