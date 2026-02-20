# ===============================================
# CNN1D phân loại flat / falling / rising
# Giữ nguyên AI + preprocessing + adaptive threshold
# FIX: label, imbalance, hậu xử lý
# ===============================================

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt

# ====== CONFIG ======
CSV_PATH = "windowed_labeled_blink.csv"
EPOCHS = 40
BATCH_SIZE = 32
THRESHOLD_PROB = 0.6   # ↓ giảm để tránh đè CNN
ALPHA = 0.0008
K = 2.5

# ====== 1. LOAD CSV + CLEAN LABEL ======
df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")

# clean label (CỰC KỲ QUAN TRỌNG)
df.iloc[:, -1] = (
    df.iloc[:, -1]
    .astype(str)
    .str.strip()
    .str.lower()
)

print("📋 Shape:", df.shape)
print("📌 Label unique:", df.iloc[:, -1].unique())

# ====== 2. SPLIT X / y ======
X = df.iloc[:, :-1].astype(np.float32).values
y_str = df.iloc[:, -1].values

labels = df.iloc[:, -1]

print("Số dòng label:", len(labels))
print("Số label == 'nan':", (labels == 'nan').sum())
print("Số label isna():", labels.isna().sum())

# In ra vài dòng bị lỗi
print(labels[labels.isna() | (labels == 'nan')].head(10))


label_map = {'flat': 0, 'falling': 1, 'rising': 2}
y = pd.Series(y_str).map(label_map)

if y.isna().sum() > 0:
    raise ValueError("❌ Có label không hợp lệ trong CSV")

y = y.values.astype(np.int32)
label_classes = np.array(['flat', 'falling', 'rising'])

# distribution
print("\n📊 Class distribution:")
for i, c in zip(*np.unique(y, return_counts=True)):
    print(f"  {label_classes[i]}: {c}")

# ====== 3. PREPROCESSING (GIỮ NGUYÊN Ý TƯỞNG) ======
# zero-mean / unit-std PER WINDOW
X_norm = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)

# first derivative
diffs = np.diff(X_norm, prepend=X_norm[:, :1], axis=1)

# stack [signal, diff]
X_proc = np.stack([X_norm, diffs], axis=-1)

# one-hot
num_classes = len(label_classes)
y_onehot = tf.keras.utils.to_categorical(y, num_classes)

# ====== 4. TRAIN / TEST SPLIT ======
X_train, X_test, y_train, y_test, y_train_raw, y_test_raw = train_test_split(
    X_proc, y_onehot, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\n✅ Train: {X_train.shape}, Test: {X_test.shape}")

# ====== 5. CLASS WEIGHT (FIX IMBALANCE) ======
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train_raw),
    y=y_train_raw
)
class_weights = dict(enumerate(class_weights))
print("⚖️ Class weights:", class_weights)

# ====== 6. CNN1D MODEL (GIỮ NHẸ) ======
model = models.Sequential([
    layers.Conv1D(16, 3, activation='relu', padding='same',
                  input_shape=X_train.shape[1:]),
    layers.BatchNormalization(),
    layers.MaxPooling1D(2),

    layers.Conv1D(16, 5, activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling1D(2),

    layers.Flatten(),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ====== 7. TRAIN ======
print("\n🚀 Training...")
history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    class_weight=class_weights,
    verbose=1
)

# ====== 8. CNN PREDICT ======
y_prob = model.predict(X_test)
y_pred_cnn = np.argmax(y_prob, axis=1)
y_true = y_test_raw

print("\n📌 CNN ONLY:")
print(classification_report(y_true, y_pred_cnn, target_names=label_classes))

# ====== 9. ADAPTIVE THRESHOLD (GIỮ – NHƯNG NHẸ TAY) ======
diff_mean = X_test[:, :, 1].mean(axis=1)

mean_ema = 0.0
std_ema = np.std(diff_mean[:10]) + 1e-6

thr_pos = np.zeros_like(diff_mean)
thr_neg = np.zeros_like(diff_mean)

for i, v in enumerate(diff_mean):
    mean_ema = (1 - ALPHA) * mean_ema + ALPHA * v
    std_ema = (1 - ALPHA) * std_ema + ALPHA * abs(v - mean_ema)
    thr_pos[i] = mean_ema + K * std_ema
    thr_neg[i] = -mean_ema - K * std_ema

# ====== 10. COMBINE CNN + THRESHOLD ======
y_pred_final = []

for i, prob in enumerate(y_prob):
    max_p = prob.max()
    label = prob.argmax()
    d = diff_mean[i]

    # chỉ override khi CNN KHÔNG TỰ TIN
    if max_p < THRESHOLD_PROB:
        if d > thr_pos[i]:
            label = 2  # rising
        elif d < thr_neg[i]:
            label = 1  # falling
        else:
            label = 0  # flat

    y_pred_final.append(label)

y_pred_final = np.array(y_pred_final)

# ====== 11. EVALUATION ======
print("\n🧠 CNN + ADAPTIVE THRESHOLD:")
print(classification_report(y_true, y_pred_final, target_names=label_classes))

cm = confusion_matrix(y_true, y_pred_final)
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()
plt.show()

# ====== 12. SAVE ======
model.save("cnn1d_signal_classifier_stable.h5")
np.save("label_classes.npy", label_classes)

print("\n✅ Saved model: cnn1d_signal_classifier_stable.h5")
