"""
SHAP feature importance analysis for FoodDarkNet.
Uses TreeExplainer on RF trained on full data (Group1 classification).
Analyzes known vs dark matter feature contributions per food category.
"""

import numpy as np
import csv
import os
import warnings
warnings.filterwarnings('ignore')

from collections import Counter
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

DATA = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT  = "/DATA/lxk/lxkzero/claude/food/results"
os.makedirs(OUT, exist_ok=True)

TOP_N     = 5000
MIN_CLASS = 20
MAX_SHAP_SAMPLES = 500   # subsample for SHAP speed

print("Loading data...")
mat_full = sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz").tocsr()

freq_mask = np.load(f"{DATA}/feature_freq_mask.npy")
all_features = []
with open(f"{DATA}/feature_matrix_features.txt") as f:
    for row in csv.DictReader(f, delimiter='\t'):
        all_features.append(row)
features = [all_features[i] for i in range(len(all_features)) if freq_mask[i]]
# Fix #3: exclude non-food LibraryIDs (Psoriasis features)
NON_FOOD_LIBS = {
    'TOP 8 Psoriasis feature - Unknown FeatureID=4262',
    'TOP19 Psoriasis feature - Unknown FeatureID=3668',
}
is_known  = np.array([
    f['library_id'] not in ('N/A', '', 'nan') and f['library_id'] not in NON_FOOD_LIBS
    for f in features
], dtype=bool)

labels = []
with open(f"{DATA}/food_samples_labels.tsv") as f:
    for row in csv.DictReader(f, delimiter='\t'):
        labels.append(row)

g1_raw  = [r['sample_type_group1'].strip() for r in labels]
fe_raw  = [r['fermented'].strip() for r in labels]
bad     = {'', 'not entered', 'not collected', 'not provided'}
g1_keep = {k for k, v in Counter(v for v in g1_raw if v not in bad).items() if v >= MIN_CLASS}
valid   = [i for i, row in enumerate(labels)
           if g1_raw[i] in g1_keep and fe_raw[i] not in bad]

freq      = np.asarray(mat_full.sum(axis=0)).ravel()
top_idx   = np.argsort(freq)[::-1][:TOP_N]
X         = mat_full[:, top_idx].toarray().astype(np.float32)[valid]
feat_info = [features[i] for i in top_idx]
feat_known = is_known[top_idx]   # bool mask: known or dark for each of top-5000

g1_vals = [g1_raw[i] for i in valid]
le_g1   = LabelEncoder(); y_g1 = le_g1.fit_transform(g1_vals)
cw_g1   = compute_class_weight('balanced', classes=le_g1.classes_, y=g1_vals)

print(f"  Samples: {len(valid)},  Features: {TOP_N}")
print(f"  Classes: {list(le_g1.classes_)}")
print(f"  Known features in top-{TOP_N}: {feat_known.sum()} ({feat_known.mean()*100:.1f}%)")
print(f"  Dark features in top-{TOP_N}: {(~feat_known).sum()} ({(~feat_known).mean()*100:.1f}%)")

# Train RF on full data
print("\nTraining RF on full data...")
clf = RandomForestClassifier(n_estimators=300, max_features='sqrt',
                              class_weight='balanced', n_jobs=-1, random_state=42)
clf.fit(X, y_g1)

# SHAP TreeExplainer
print(f"Computing SHAP values (subsample={MAX_SHAP_SAMPLES})...")
np.random.seed(42)
shap_idx = np.random.choice(len(X), size=min(MAX_SHAP_SAMPLES, len(X)), replace=False)
X_shap   = X[shap_idx]
y_shap   = y_g1[shap_idx]

explainer   = shap.TreeExplainer(clf)
shap_raw = explainer.shap_values(X_shap)
# Handle both old (list of 2D) and new (3D array) shap API
if isinstance(shap_raw, np.ndarray) and shap_raw.ndim == 3:
    # new shap: (n_samples, n_features, n_classes)
    shap_values = [shap_raw[:, :, c] for c in range(shap_raw.shape[2])]
elif isinstance(shap_raw, list):
    shap_values = shap_raw  # old shap: list of (n_samples, n_features)
else:
    shap_values = [shap_raw]

n_classes = len(le_g1.classes_)
print(f"  SHAP computed: {n_classes} classes x {X_shap.shape[0]} samples x {X_shap.shape[1]} features")

# ── 1. Global feature importance: mean |SHAP| across all classes ──────────────
mean_abs_shap = np.mean([np.abs(shap_values[c]) for c in range(n_classes)], axis=0)  # (n_samples, n_feats)
global_importance = mean_abs_shap.mean(axis=0)   # (n_feats,)

top20_idx      = np.argsort(global_importance)[::-1][:20]
top20_feats    = [feat_info[i] for i in top20_idx]
top20_known    = feat_known[top20_idx]
top20_imp      = global_importance[top20_idx]

print("\nTop 20 features by mean |SHAP|:")
print(f"  {'Rank':<4} {'Known':<6} {'LibraryID':<30} {'mass':<10} {'SHAP':.6}")
for rank, (fi, kn, imp) in enumerate(zip(top20_feats, top20_known, top20_imp), 1):
    lid = fi.get('library_id', 'N/A')
    pm  = fi.get('parent_mass', '')
    tag = 'known' if kn else 'dark'
    print(f"  {rank:<4} {tag:<6} {lid[:28]:<30} {pm:<10} {imp:.6f}")

# Save top features table
rows_top = []
for rank, (fi, kn, imp) in enumerate(zip(top20_feats, top20_known, top20_imp), 1):
    rows_top.append({
        'rank': rank,
        'type': 'known' if kn else 'dark_matter',
        'library_id':   fi.get('library_id', 'N/A'),
        'parent_mass':  fi.get('parent_mass', ''),
        'rt_mean':      fi.get('rt_mean', ''),
        'mean_abs_shap': f"{imp:.6f}",
    })
with open(f"{OUT}/shap_top20_features.tsv", 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows_top[0].keys()), delimiter='\t')
    w.writeheader(); w.writerows(rows_top)

# ── 2. Known vs dark contribution per class (fix #2: per-feature mean SHAP) ──
print("\nKnown vs Dark SHAP contribution per class:")
print(f"  {'Class':<20} {'known_total%':>13} {'dark_total%':>11} {'known_per_feat':>15} {'dark_per_feat':>14} {'ratio(k/d)':>11}")
class_contrib = []
n_known = int(feat_known.sum())
n_dark  = int((~feat_known).sum())
for c, cls_name in enumerate(le_g1.classes_):
    sv = np.abs(shap_values[c])                        # (n_samples, n_feats)
    # total fraction (biased by feature count)
    known_frac = sv[:, feat_known].sum() / (sv.sum() + 1e-12)
    dark_frac  = sv[:, ~feat_known].sum() / (sv.sum() + 1e-12)
    # per-feature mean |SHAP| (fix #2: unbiased by feature count)
    known_per_feat = sv[:, feat_known].mean()           # mean over samples AND known feats
    dark_per_feat  = sv[:, ~feat_known].mean()          # mean over samples AND dark feats
    ratio_kd = known_per_feat / (dark_per_feat + 1e-12)
    class_contrib.append({
        'class':            cls_name,
        'known_total_frac': known_frac,
        'dark_total_frac':  dark_frac,
        'known_per_feat':   known_per_feat,
        'dark_per_feat':    dark_per_feat,
        'ratio_known_over_dark': ratio_kd,
        'known_n_feats':    n_known,
        'dark_n_feats':     n_dark,
    })
    print(f"  {cls_name:<20} {known_frac*100:>12.1f}% {dark_frac*100:>10.1f}% "
          f"{known_per_feat:>15.6f} {dark_per_feat:>14.6f} {ratio_kd:>11.2f}x")

with open(f"{OUT}/shap_class_contribution_v2.tsv", 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(class_contrib[0].keys()), delimiter='\t')
    w.writeheader()
    for r in class_contrib:
        w.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()})

# ── 3. Per-class top dark matter features ─────────────────────────────────────
print("\nTop 10 dark matter features per class:")
top_dark_per_class = {}
for c, cls_name in enumerate(le_g1.classes_):
    sv_dark = np.abs(shap_values[c])[:, ~feat_known]
    dark_imp = sv_dark.mean(axis=0)
    top10_d  = np.argsort(dark_imp)[::-1][:10]
    dark_feats_all = [feat_info[i] for i in np.where(~feat_known)[0]]
    top_dark_per_class[cls_name] = [(dark_feats_all[i], dark_imp[i]) for i in top10_d]
    print(f"  {cls_name}:")
    for fi, imp in top_dark_per_class[cls_name][:5]:
        print(f"    mass={fi.get('parent_mass','?'):<10}  rt={fi.get('rt_mean','?'):<8}  SHAP={imp:.5f}")

# ── 4. Visualization: known vs dark SHAP bar chart per class ─────────────────
fig, ax = plt.subplots(figsize=(10, 6))
classes      = [r['class'] for r in class_contrib]
kn_per_feat  = [r['known_per_feat'] * 1000 for r in class_contrib]   # scale for visibility
dk_per_feat  = [r['dark_per_feat']  * 1000 for r in class_contrib]
kn_fracs     = [r['known_total_frac'] * 100 for r in class_contrib]
dk_fracs     = [r['dark_total_frac']  * 100 for r in class_contrib]
x = np.arange(len(classes))
w = 0.38
# Plot per-feature mean |SHAP| (unbiased by feature count) — fix #2
bars_k = ax.bar(x - w/2, kn_per_feat, w, label=f'Known (n={n_known})', color='#2E74B5', alpha=0.85)
bars_d = ax.bar(x + w/2, dk_per_feat, w, label=f'Dark matter (n={n_dark})', color='#E74C3C', alpha=0.85)
ax.set_xlabel('Food category (Group1)', fontsize=11)
ax.set_ylabel('Per-feature mean |SHAP| (x1000)', fontsize=11)
ax.set_title('Per-feature mean |SHAP| per food category\n'
             f'(known n={n_known} vs dark n={n_dark}; normalized by feature count)',
             fontsize=11)
ax.set_xticks(x); ax.set_xticklabels(classes, fontsize=10)
ax.legend(fontsize=10)
ax.set_ylim(0, max(kn_per_feat + dk_per_feat) * 1.35)
for bar in bars_k:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
            f"{bar.get_height():.3f}", ha='center', va='bottom', fontsize=8)
for bar in bars_d:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
            f"{bar.get_height():.3f}", ha='center', va='bottom', fontsize=8)
# Add total-fraction annotation
for i, (kf, df) in enumerate(zip(kn_fracs, dk_fracs)):
    ax.annotate(f"total: K={kf:.0f}%/D={df:.0f}%", xy=(x[i], 0),
                xytext=(x[i], -max(kn_per_feat+dk_per_feat)*0.12),
                ha='center', fontsize=7, color='gray')
plt.tight_layout()
fig.savefig(f"{OUT}/shap_known_vs_dark_v2.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved: {OUT}/shap_known_vs_dark_v2.png")

# ── 5. Global summary bar: top-20 colored by known/dark ───────────────────────
fig2, ax2 = plt.subplots(figsize=(10, 6))
colors = ['#2E74B5' if k else '#E74C3C' for k in top20_known]
bars   = ax2.barh(range(20)[::-1], top20_imp, color=colors, alpha=0.85)
feat_labels = []
for fi, kn in zip(top20_feats, top20_known):
    lid = fi.get('library_id', 'N/A')
    pm  = fi.get('parent_mass', '')
    if lid not in ('N/A', '', 'nan'):
        lbl = f"{lid[:22]} ({pm})"
    else:
        lbl = f"dark m/z={float(pm):.2f}" if pm else f"dark unknown"
    feat_labels.append(lbl)
ax2.set_yticks(range(20)[::-1])
ax2.set_yticklabels(feat_labels, fontsize=8)
ax2.set_xlabel('Mean |SHAP value| (Group1 classification)', fontsize=10)
ax2.set_title('Top 20 features by SHAP importance\n(blue=known/annotated, red=dark matter)', fontsize=11)
patch_k = mpatches.Patch(color='#2E74B5', label='Known (annotated)')
patch_d = mpatches.Patch(color='#E74C3C', label='Dark matter (unannotated)')
ax2.legend(handles=[patch_k, patch_d], fontsize=10)
plt.tight_layout()
fig2.savefig(f"{OUT}/shap_top20_barchart.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {OUT}/shap_top20_barchart.png")

# ── 6. Summary stats ─────────────────────────────────────────────────────────
n_top20_dark  = int((~top20_known).sum())
n_top20_known_cnt = int(top20_known.sum())
avg_dark_frac   = np.mean([r['dark_total_frac']  for r in class_contrib]) * 100
avg_known_frac  = np.mean([r['known_total_frac'] for r in class_contrib]) * 100
avg_known_pf    = np.mean([r['known_per_feat']   for r in class_contrib])
avg_dark_pf     = np.mean([r['dark_per_feat']    for r in class_contrib])
avg_ratio       = np.mean([r['ratio_known_over_dark'] for r in class_contrib])

print(f"\n=== SHAP Summary (v2 — per-feature normalized) ===")
print(f"  Top-20 features: {n_top20_dark} dark matter, {n_top20_known_cnt} known")
print(f"  Average dark total fraction: {avg_dark_frac:.1f}%  (biased by n_feats)")
print(f"  Average known total fraction: {avg_known_frac:.1f}%")
print(f"  Per-feature mean |SHAP|: known={avg_known_pf:.6f}  dark={avg_dark_pf:.6f}")
print(f"  Ratio known/dark per feature: {avg_ratio:.2f}x  (known features ~{avg_ratio:.1f}x more important each)")
print(f"  Feature pool: {feat_known.sum()} known ({feat_known.mean()*100:.1f}%) + "
      f"{(~feat_known).sum()} dark ({(~feat_known).mean()*100:.1f}%)")
print(f"\nSaved: {OUT}/shap_top20_features.tsv")
print(f"Saved: {OUT}/shap_class_contribution_v2.tsv")
