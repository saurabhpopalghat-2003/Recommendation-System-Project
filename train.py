"""
train.py — Hybrid Recommender Training Script
═══════════════════════════════════════════════
Trains:
  1. SVD Collaborative Filtering  (via Surprise library)
  2. TF-IDF Content-Based model   (via scikit-learn)
  3. Saves a unified model dict   → model/hybrid_model.pkl

Usage:
    python train.py           # basic train
    python train.py --cv      # with cross-validation
    python train.py --tune    # with factor sweep
"""

import argparse, os, pickle, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

# ── Surprise ─────────────────────────────────────────────────────────────────
try:
    from surprise import SVD, Dataset, Reader, accuracy
    from surprise.model_selection import cross_validate, train_test_split as s_split
except ImportError:
    print("[ERROR] Install surprise:  pip install scikit-surprise")
    exit(1)

DATA_PATH  = Path("data/ml-100k")
MODEL_DIR  = Path("model")
MODEL_FILE = MODEL_DIR / "hybrid_model.pkl"

# ── CLI args ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--cv",   action="store_true", help="Run 5-fold cross-validation")
parser.add_argument("--tune", action="store_true", help="Sweep latent factor count")
parser.add_argument("--factors", type=int, default=100, help="SVD latent factors (default 100)")
parser.add_argument("--epochs",  type=int, default=20,  help="SGD epochs (default 20)")
parser.add_argument("--cf-weight", type=float, default=0.6, help="CF blend weight 0-1 (default 0.6)")
args = parser.parse_args()

# ═══════════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[1/5] Loading data...")
if not (DATA_PATH / "u.data").exists():
    print(f"[ERROR] Dataset not found at {DATA_PATH}. Run: python download_data.py")
    exit(1)

cols    = ["user_id", "movie_id", "rating", "timestamp"]
ratings = pd.read_csv(DATA_PATH / "u.data", sep="\t", names=cols)

mcols   = ["movie_id","title","release_date","video_date","url"] + [f"g{i}" for i in range(19)]
movies  = pd.read_csv(DATA_PATH / "u.item", sep="|", names=mcols, encoding="latin-1")

genre_names = ["unknown","Action","Adventure","Animation","Children's","Comedy",
               "Crime","Documentary","Drama","Fantasy","Film-Noir","Horror",
               "Musical","Mystery","Romance","Sci-Fi","Thriller","War","Western"]
movies["genres"] = movies[[f"g{i}" for i in range(19)]].apply(
    lambda r: " ".join([genre_names[i] for i, v in enumerate(r) if v == 1]), axis=1
)

print(f"    ✓ {len(ratings):,} ratings | {movies['movie_id'].nunique():,} movies | "
      f"{ratings['user_id'].nunique():,} users")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. COLLABORATIVE FILTERING  (SVD via Surprise)
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n[2/5] Training SVD Collaborative Filter (factors={args.factors}, epochs={args.epochs})...")
t0 = time.time()

reader  = Reader(rating_scale=(1, 5))
dataset = Dataset.load_from_df(ratings[["user_id","movie_id","rating"]], reader)

metrics_dict = {}

# Optional cross-validation
if args.cv:
    print("      Running 5-fold cross-validation (this takes ~2 min)...")
    cv_res = cross_validate(
        SVD(n_factors=args.factors, n_epochs=args.epochs, random_state=42),
        dataset, measures=["RMSE","MAE"], cv=5, verbose=True
    )
    metrics_dict["cv_results"] = {
        "Fold":    list(range(1, 6)),
        "RMSE":    cv_res["test_rmse"].tolist(),
        "MAE":     cv_res["test_mae"].tolist(),
        "Fit (s)": cv_res["fit_time"].tolist(),
    }
    print(f"      CV RMSE: {cv_res['test_rmse'].mean():.4f} ± {cv_res['test_rmse'].std():.4f}")

# Optional factor sweep
if args.tune:
    print("      Sweeping factor counts [10,20,50,100,150,200]...")
    factor_rmse = []
    for nf in [10, 20, 50, 100, 150, 200]:
        trainset, testset = s_split(dataset, test_size=0.2, random_state=42)
        m = SVD(n_factors=nf, n_epochs=args.epochs, random_state=42)
        m.fit(trainset)
        preds = m.test(testset)
        rmse  = accuracy.rmse(preds, verbose=False)
        factor_rmse.append([nf, round(rmse, 4)])
        print(f"        factors={nf:3d} → RMSE={rmse:.4f}")
    metrics_dict["factor_rmse"] = factor_rmse

# Final train/test split
trainset_raw, testset = s_split(dataset, test_size=0.2, random_state=42)
cf_model = SVD(n_factors=args.factors, n_epochs=args.epochs, random_state=42)
cf_model.fit(trainset_raw)
preds    = cf_model.test(testset)
rmse     = accuracy.rmse(preds, verbose=False)
mae      = accuracy.mae(preds,  verbose=False)

metrics_dict["rmse"] = round(rmse, 4)
metrics_dict["mae"]  = round(mae,  4)

print(f"    ✓ SVD trained in {time.time()-t0:.1f}s | RMSE={rmse:.4f} | MAE={mae:.4f}")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. CONTENT-BASED FILTERING  (TF-IDF on genres)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[3/5] Building Content-Based (TF-IDF genre vectors)...")
t1 = time.time()

movies_clean = movies[["movie_id","genres"]].dropna()
movies_clean = movies_clean[movies_clean["genres"].str.strip() != ""]

tfidf  = TfidfVectorizer(token_pattern=r"[A-Za-z'\-]+")
tfidf_matrix = tfidf.fit_transform(movies_clean["genres"])
cb_matrix    = cosine_similarity(tfidf_matrix, tfidf_matrix)  # shape: (N, N)
movie_ids    = movies_clean["movie_id"].tolist()

print(f"    ✓ Content matrix: {cb_matrix.shape} | "
      f"Vocab size: {len(tfidf.vocabulary_)} | {time.time()-t1:.1f}s")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. SANITY CHECK
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[4/5] Sanity check — recommend for user 1...")
uid   = 1
rated = set(ratings[ratings["user_id"]==uid]["movie_id"])
cands = [mid for mid in movie_ids if mid not in rated][:200]
sample_scores = []
for cid in cands[:50]:
    pred = cf_model.predict(uid, cid).est
    cidx = movie_ids.index(cid)
    sample_scores.append((cid, round(pred,2)))
sample_scores.sort(key=lambda x: x[1], reverse=True)
id_title = dict(zip(movies["movie_id"], movies["title"]))
print("    Top-5 CF recommendations for User 1:")
for mid, score in sample_scores[:5]:
    print(f"      {id_title.get(mid,'?'):40s}  CF={score}")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. SAVE MODEL
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[5/5] Saving model...")
MODEL_DIR.mkdir(exist_ok=True)

model_bundle = {
    "cf_model":   cf_model,
    "cb_matrix":  cb_matrix,
    "movie_ids":  movie_ids,
    "tfidf":      tfidf,
    "cf_weight":  args.cf_weight,
    "metrics":    metrics_dict,
    "trained_on": pd.Timestamp.now().isoformat(),
    "config": {
        "n_factors": args.factors,
        "n_epochs":  args.epochs,
        "dataset":   "MovieLens 100K"
    }
}
with open(MODEL_FILE, "wb") as f:
    pickle.dump(model_bundle, f)

size_mb = MODEL_FILE.stat().st_size / 1024 / 1024
print(f"    ✓ Model saved → {MODEL_FILE}  ({size_mb:.1f} MB)")

print("""
╔══════════════════════════════════════════════════╗
║  ✅  Training complete!                          ║
║                                                  ║
║  Launch the app:  streamlit run app.py           ║
╚══════════════════════════════════════════════════╝
""")
