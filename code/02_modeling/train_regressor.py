"""
Nutritional quality prediction from MS/MS features.
Uses XGBoost (hist) for speed. Top 5000 high-frequency features only.
"""

import numpy as np
import csv
import os
from scipy import sparse
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

DATA    = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT     = "/DATA/lxk/lxkzero/claude/food/results"
TOP_N   = 5000   # top-N most frequent features
TARGETS = ['energy_kcal', 'protein_g', 'fat_g', 'carb_g']  # sugar/fiber absent
os.makedirs(OUT, exist_ok=True)

# ── Load feature matrix ───────────────────────────────────────────────────────
print("Loading feature matrix...")
mat = sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz")
print(f"  Full matrix: {mat.shape}")

# Select top-N features by frequency
freq = np.asarray(mat.sum(axis=0)).flatten()
top_idx = np.argsort(freq)[::-1][:TOP_N]
mat_top = mat[:, top_idx].toarray().astype(np.float32)
print(f"  Reduced to top {TOP_N} features: {mat_top.shape}")

# ── Load sample order ─────────────────────────────────────────────────────────
samples_order = []
with open(f"{DATA}/food_samples_labels.tsv") as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        samples_order.append(row['filename'])

# ── Load nutrition labels ─────────────────────────────────────────────────────
print("Loading nutrition labels...")
label_file = f"{DATA}/sample_nutrition_labels_extended.tsv"
if not os.path.exists(label_file):
    label_file = f"{DATA}/sample_nutrition_labels.tsv"
nutrition = {}
with open(label_file) as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        fn = row['filename']
        score = float(row.get('match_score', '1') or '0')
        if score < 0.7 and row.get('match_method') == 'fuzzy_name':
            continue  # skip low-confidence fuzzy matches
        vals = {}
        for t in TARGETS:
            v = row.get(t, '')
            vals[t] = float(v) if v else np.nan
        if not np.isnan(vals.get('energy_kcal', np.nan)):
            nutrition[fn] = vals

print(f"  High-confidence samples with nutrition: {len(nutrition)}")

# ── Align X, Y ────────────────────────────────────────────────────────────────
keep_idx, y_dict = [], {t: [] for t in TARGETS}
for i, fn in enumerate(samples_order):
    if fn in nutrition:
        keep_idx.append(i)
        for t in TARGETS:
            y_dict[t].append(nutrition[fn].get(t, np.nan))

X = mat_top[keep_idx, :]
print(f"  Aligned samples: {len(keep_idx)}")

# ── Train XGBoost regressors ──────────────────────────────────────────────────
try:
    import xgboost as xgb
    model_cls = lambda: xgb.XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.5,
        n_jobs=-1, random_state=42, tree_method='hist',
        verbosity=0
    )
    model_name = "XGBoost"
except ImportError:
    from sklearn.ensemble import RandomForestRegressor
    model_cls = lambda: RandomForestRegressor(
        n_estimators=100, max_features='sqrt', n_jobs=-1, random_state=42
    )
    model_name = "RandomForest"

print(f"\nModel: {model_name}")
results = []
cv = KFold(n_splits=5, shuffle=True, random_state=42)

for target in TARGETS:
    y_full = np.array(y_dict[target])
    valid  = ~np.isnan(y_full)
    y      = y_full[valid]
    X_t    = X[valid, :]

    if len(y) < 50:
        print(f"\n{target}: skipping (only {len(y)} samples)")
        continue

    print(f"\n{'─'*50}")
    print(f"Target: {target}  n={len(y)}, mean={y.mean():.2f}, std={y.std():.2f}")

    r2_s, rmse_s, mae_s = [], [], []
    for train_i, test_i in cv.split(X_t):
        m = model_cls()
        m.fit(X_t[train_i], y[train_i])
        yp = m.predict(X_t[test_i])
        r2_s.append(r2_score(y[test_i], yp))
        rmse_s.append(np.sqrt(mean_squared_error(y[test_i], yp)))
        mae_s.append(mean_absolute_error(y[test_i], yp))

    print(f"  R²   = {np.mean(r2_s):.4f} ± {np.std(r2_s):.4f}")
    print(f"  RMSE = {np.mean(rmse_s):.4f} ± {np.std(rmse_s):.4f}")
    print(f"  MAE  = {np.mean(mae_s):.4f} ± {np.std(mae_s):.4f}")

    results.append({
        'target': target, 'model': model_name,
        'n_samples': len(y),
        'mean_value': f"{y.mean():.2f}", 'std_value': f"{y.std():.2f}",
        'r2': f"{np.mean(r2_s):.4f}", 'r2_std': f"{np.std(r2_s):.4f}",
        'rmse': f"{np.mean(rmse_s):.4f}", 'rmse_std': f"{np.std(rmse_s):.4f}",
        'mae': f"{np.mean(mae_s):.4f}", 'mae_std': f"{np.std(mae_s):.4f}",
    })

# ── Save results ──────────────────────────────────────────────────────────────
fields = ['target','model','n_samples','mean_value','std_value',
          'r2','r2_std','rmse','rmse_std','mae','mae_std']
out_path = f"{OUT}/regression_results.tsv"
with open(out_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fields, delimiter='\t')
    writer.writeheader()
    writer.writerows(results)

print(f"\n{'='*50}")
print(f"{'Target':<15} {'N':>6} {'R²':>8} {'RMSE':>10} {'MAE':>8}")
print("-"*50)
for r in results:
    print(f"{r['target']:<15} {r['n_samples']:>6} {r['r2']:>8} {r['rmse']:>10} {r['mae']:>8}")
print(f"\nSaved: {out_path}")
