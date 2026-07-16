"""
Feature importance analysis and chemical dark matter index.

1. Train RF classifiers on Group1/Fermented tasks, extract top features
2. Join with feature metadata (parent_mass, RT, LibraryID, SMILES)
3. Classify each feature as: known (LibraryID != N/A), annotated, or dark_matter
4. Compute dark matter index per food category
5. Output: results/feature_importance_top.tsv, results/dark_matter_index.tsv
"""

import numpy as np
import csv
import os
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

DATA   = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT    = "/DATA/lxk/lxkzero/claude/food/results"
os.makedirs(OUT, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading matrix and metadata...")
mat = sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz")

labels = []
with open(f"{DATA}/food_samples_labels.tsv") as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        labels.append(row)

# Load feature metadata (filtered features, freq_mask applied)
freq_mask = np.load(f"{DATA}/feature_freq_mask.npy")

all_features = []
with open(f"{DATA}/feature_matrix_features.txt") as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        all_features.append(row)

features = [all_features[i] for i in range(len(all_features)) if freq_mask[i]]
print(f"  Matrix: {mat.shape}, Features: {len(features)}")

# ── Feature annotation status ─────────────────────────────────────────────────
print("\nAnnotating features...")
n_known = sum(1 for f in features if f['library_id'] not in ('N/A', '', 'nan'))
n_total = len(features)
print(f"  Total features: {n_total}")
print(f"  Known (LibraryID match): {n_known} ({n_known/n_total*100:.1f}%)")
print(f"  Unknown (dark matter): {n_total - n_known} ({(n_total-n_known)/n_total*100:.1f}%)")

# ── Train RF for Group1, extract importances ──────────────────────────────────
def get_importances(label_col, min_samples=30, n_estimators=200):
    raw = [r[label_col].strip() for r in labels]
    from collections import Counter
    valid = {k for k, v in Counter(raw).items() if v >= min_samples and k not in ('','not entered','not collected','not provided')}
    idx = [i for i, l in enumerate(raw) if l in valid]
    y_raw = [raw[i] for i in idx]
    X = mat[idx, :]
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    rf = RandomForestClassifier(n_estimators=n_estimators, max_features='sqrt',
                                 n_jobs=-1, random_state=42, class_weight='balanced')
    rf.fit(X, y)
    return rf.feature_importances_, le.classes_

print("\nTraining RF for Group1 importance...")
fi_g1, classes_g1 = get_importances('sample_type_group1')
print(f"  Classes: {classes_g1}")

print("Training RF for Fermented importance...")
fi_fe, classes_fe = get_importances('fermented')
print(f"  Classes: {classes_fe}")

print("Training RF for Group3 importance...")
fi_g3, classes_g3 = get_importances('sample_type_group3')
print(f"  Classes: {classes_g3}")

# ── Save top features per task ────────────────────────────────────────────────
print("\nSaving top feature tables...")
out_path = f"{OUT}/feature_importance_top.tsv"
TOP = 500

with open(out_path, 'w', newline='') as f:
    writer = csv.writer(f, delimiter='\t')
    writer.writerow(['rank', 'task', 'feature_idx', 'cluster_index',
                     'parent_mass', 'rt_mean', 'library_id', 'smiles',
                     'importance', 'annotation_status'])
    for task, fi in [('group1', fi_g1), ('fermented', fi_fe), ('group3', fi_g3)]:
        top_idx = np.argsort(fi)[::-1][:TOP]
        for rank, idx in enumerate(top_idx):
            feat = features[idx]
            lib = feat['library_id']
            status = 'known' if lib not in ('N/A', '', 'nan') else 'dark_matter'
            writer.writerow([rank+1, task, idx,
                             feat['cluster_index'], feat['parent_mass'],
                             feat['rt_mean'], lib, feat['smiles'][:50] if feat['smiles'] else '',
                             f"{fi[idx]:.6f}", status])

print(f"  Saved {out_path}")

# ── Dark matter index per food category ───────────────────────────────────────
print("\nComputing dark matter index per food category...")

# For each sample, count features present and how many are known vs unknown
annotation_arr = np.array([
    1 if f['library_id'] not in ('N/A', '', 'nan') else 0
    for f in features
], dtype=np.float32)

dark_matter_idx = []
label_col = 'sample_type_group2'

from collections import defaultdict
cat_known = defaultdict(list)
cat_total = defaultdict(list)

mat_dense_annot = mat.tocsr().multiply(annotation_arr)

for i, row in enumerate(labels):
    cat = row[label_col].strip()
    if not cat or cat in ('not entered','not provided'):
        continue
    total_feats = mat.getrow(i).nnz
    known_feats = int(mat_dense_annot.getrow(i).sum())
    if total_feats > 0:
        cat_total[cat].append(total_feats)
        cat_known[cat].append(known_feats)

out_dm = f"{OUT}/dark_matter_index.tsv"
with open(out_dm, 'w', newline='') as f:
    writer = csv.writer(f, delimiter='\t')
    writer.writerow(['food_category', 'n_samples', 'mean_total_features',
                     'mean_known_features', 'mean_unknown_features',
                     'dark_matter_ratio', 'known_ratio'])
    for cat in sorted(cat_total.keys(), key=lambda x: -len(cat_total[x])):
        n = len(cat_total[cat])
        if n < 5:
            continue
        mt = np.mean(cat_total[cat])
        mk = np.mean(cat_known[cat])
        mu = mt - mk
        dm_ratio = mu / mt if mt > 0 else 0
        writer.writerow([cat, n, f"{mt:.1f}", f"{mk:.1f}", f"{mu:.1f}",
                         f"{dm_ratio:.4f}", f"{1-dm_ratio:.4f}"])

print(f"  Saved {out_dm}")

# Print summary
print("\nDark matter index by food category:")
print(f"  {'Category':<25} {'N':>5} {'Total feat':>11} {'Known':>7} {'DM ratio':>10}")
print("  " + "-"*62)
with open(out_dm) as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        print(f"  {row['food_category']:<25} {row['n_samples']:>5} "
              f"{row['mean_total_features']:>11} {row['mean_known_features']:>7} "
              f"{row['dark_matter_ratio']:>10}")

print(f"\nGlobal dark matter index: {(n_total-n_known)/n_total*100:.1f}% of all features are unannotated")
