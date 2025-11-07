# Nama   : DANIEL PRAYMADYA PASARIBU
# NIM    : 44212431022
# KELAS  : MK RPL 2024
# ================================================
# ================================================
# ================================================
# EMNIST Letters + HOG + SVM + LOOCV (Fast + ETA + Checkpoint)
# ================================================

import os, time, numpy as np, pandas as pd, joblib
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix
from skimage.feature import hog
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt

# === 1) PATH SETUP ===
BASE_DIR = os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, "emnist-letters-train.csv")
assert os.path.exists(CSV_PATH), f"File tidak ditemukan: {CSV_PATH}"

# === 2) LOAD DATA (subset 13.000) ===
print("📂 Memuat dataset...")
df = pd.read_csv(CSV_PATH, header=None)
y_all = df.iloc[:, 0].values.astype(np.int32) - 1
X_all = df.iloc[:, 1:].values.astype(np.uint8).reshape(-1, 28, 28)
print("Dataset:", X_all.shape)

# Sampling balanced 500 per class
rng = np.random.default_rng(42)
idxs = np.concatenate([rng.choice(np.where(y_all == c)[0], 500, replace=False) for c in range(26)])
X, y = X_all[idxs], y_all[idxs]
print("Sampled:", X.shape)

# === 3) HOG FEATURES ===
hog_cache = os.path.join(CACHE_DIR, "hog_features_13000.pkl")
if os.path.exists(hog_cache):
    print("🔄 Loading cached HOG features...")
    X_hog = joblib.load(hog_cache)
else:
    print("⚙️  Computing HOG features (first time)...")
    HOG_PARAMS = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(1, 1), block_norm="L2-Hys")
    X_hog = np.vstack([hog(img, **HOG_PARAMS) for img in tqdm(X, desc="HOG Extraction")])
    joblib.dump(X_hog, hog_cache)
    print("✅ Saved HOG cache:", hog_cache)

# === 4) MODEL ===
pipeline = Pipeline([
    ("scaler", StandardScaler(with_mean=False)),
    ("clf", LinearSVC(C=0.25, max_iter=5000, dual=False))
])

# === 5) CHECKPOINT ===
ckpt_path = os.path.join(BASE_DIR, "loocv_eta_checkpoint.pkl")
preds, done_idx = [], set()

if os.path.exists(ckpt_path):
    ckpt = joblib.load(ckpt_path)
    preds = ckpt["preds"]
    done_idx = set(ckpt["done_idx"])
    print(f"🔁 Melanjutkan dari checkpoint, progress: {len(done_idx)}/13000 sampel.")
else:
    print("🚀 Mulai LOOCV dari awal...")

# === 6) LOOCV dengan ETA dan checkpoint ===
N = len(X_hog)
BATCH = 100  # batch size tiap checkpoint
start_time = time.time()
times = []

def loocv_task(i):
    X_train = np.delete(X_hog, i, axis=0)
    y_train = np.delete(y, i, axis=0)
    X_test = X_hog[i].reshape(1, -1)
    pipeline.fit(X_train, y_train)
    return pipeline.predict(X_test)[0]

for start in tqdm(range(0, N, BATCH), desc="LOOCV Progress"):
    batch_idx = [i for i in range(start, min(start + BATCH, N)) if i not in done_idx]
    if not batch_idx:
        continue

    t0 = time.time()
    batch_preds = joblib.Parallel(n_jobs=4)(
        joblib.delayed(loocv_task)(i) for i in batch_idx
    )
    batch_time = time.time() - t0
    times.append(batch_time)

    for i, pred in zip(batch_idx, batch_preds):
        preds.append(pred)
        done_idx.add(i)

    # ETA calculation
    avg_time = np.mean(times[-5:]) if len(times) > 5 else np.mean(times)
    remaining_batches = (N - len(done_idx)) / BATCH
    eta_hrs = (avg_time * remaining_batches) / 3600
    print(f"⏱️  Batch {len(done_idx)//BATCH}/{N//BATCH} selesai. ETA ≈ {eta_hrs:.2f} jam lagi")

    joblib.dump({"preds": preds, "done_idx": list(done_idx)}, ckpt_path)

elapsed = time.time() - start_time
print(f"\n✅ LOOCV selesai dalam {elapsed/3600:.2f} jam total.")

# === 7) EVALUASI ===
y_pred = np.array(preds)
acc = accuracy_score(y, y_pred)
prec = precision_score(y, y_pred, average="macro", zero_division=0)
f1 = f1_score(y, y_pred, average="macro", zero_division=0)

print(f"\n🎯 HASIL AKHIR:")
print(f"Akurasi   : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"F1-score  : {f1:.4f}")

cm = confusion_matrix(y, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, cmap="Blues")
plt.title("Confusion Matrix (LOOCV + ETA)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("confusion_matrix_loocv_eta.png")
plt.close()

joblib.dump(
    {"y_true": y, "y_pred": y_pred, "accuracy": acc, "precision": prec, "f1": f1, "cm": cm},
    "final_results_eta.pkl"
)

print("\n📁 Semua hasil disimpan di folder project kamu.")
