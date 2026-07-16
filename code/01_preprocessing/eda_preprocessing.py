"""
EDA and preprocessing for FoodDarkNet project.

Steps:
1. Load sparse feature matrix (3779 x 113277)
2. Filter non-food samples (plasma, water, mineral, supplement)
3. Filter low-frequency features (present in < 5 samples)
4. Report class distributions at multiple ontology levels
5. PCA + UMAP visualization (saved as PNG)
6. Save filtered matrix and labels
"""

import numpy as np
import csv
import os
from scipy import sparse
from collections import Counter

DATA = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT  = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("Step 1: Loading feature matrix and metadata...")
mat = sparse.load_npz(f"{DATA}/feature_matrix.npz")
print(f"  Raw matrix: {mat.shape}, nnz={mat.nnz}")

samples = []
with open(f"{DATA}/feature_matrix_samples.txt") as f:
    samples = [l.strip() for l in f]

meta = {}
with open(f"{DATA}/feature_matrix_metadata.tsv") as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        meta[row['filename']] = row

# ── 2. Filter non-food samples ────────────────────────────────────────────────
print("\nStep 2: Filtering non-food samples...")
EXCLUDE_GROUP1 = {'plasma', 'water', 'mineral', 'not provided', 'not collected', ''}
keep_mask = []
for fn in samples:
    g1 = meta[fn]['sample_type_group1'].strip()
    keep_mask.append(g1 not in EXCLUDE_GROUP1)

keep_idx = np.where(keep_mask)[0]
mat_food = mat[keep_idx, :]
samples_food = [samples[i] for i in keep_idx]
print(f"  Kept {len(samples_food)} food samples (removed {len(samples)-len(samples_food)} non-food)")

g1_counts = Counter(meta[fn]['sample_type_group1'] for fn in samples_food)
print("  Group1 distribution:")
for k, v in g1_counts.most_common():
    print(f"    {v:4d}  {k}")

# ── 3. Filter low-frequency features ─────────────────────────────────────────
print("\nStep 3: Filtering low-frequency features (min 5 samples)...")
feature_freq = np.asarray(mat_food.sum(axis=0)).flatten()
freq_mask = feature_freq >= 5
mat_filtered = mat_food[:, freq_mask]
print(f"  Features: {mat_food.shape[1]} -> {mat_filtered.shape[1]} (removed {(~freq_mask).sum()} rare features)")
print(f"  Final matrix: {mat_filtered.shape}, nnz={mat_filtered.nnz}")
print(f"  Density: {mat_filtered.nnz / (mat_filtered.shape[0]*mat_filtered.shape[1]):.4%}")

# feature frequency stats
print(f"  Feature freq stats: min={feature_freq[freq_mask].min():.0f}, "
      f"median={np.median(feature_freq[freq_mask]):.0f}, "
      f"max={feature_freq[freq_mask].max():.0f}")

# ── 4. Label distributions ────────────────────────────────────────────────────
print("\nStep 4: Label distributions...")
for level in ['sample_type_common', 'sample_type_group2', 'sample_type_group3']:
    counts = Counter(meta[fn][level].strip() for fn in samples_food)
    valid = {k: v for k, v in counts.items() if k and v >= 5}
    print(f"\n  {level} (categories with >=5 samples: {len(valid)}):")
    for k, v in sorted(valid.items(), key=lambda x: -x[1])[:15]:
        print(f"    {v:4d}  {k}")

fermented = Counter(meta[fn]['fermented'].strip() for fn in samples_food)
print(f"\n  Fermented: {dict(fermented)}")

# ── 5. Save filtered matrix and labels ───────────────────────────────────────
print("\nStep 5: Saving filtered matrix and labels...")
sparse.save_npz(f"{OUT}/feature_matrix_filtered.npz", mat_filtered)
print(f"  Saved feature_matrix_filtered.npz")

# Save which features were kept (boolean mask into original feature list)
np.save(f"{OUT}/feature_freq_mask.npy", freq_mask)
np.save(f"{OUT}/food_sample_mask.npy", np.array(keep_mask))

# Save filtered sample list + key labels
LABEL_COLS = ['filename','sample_type_common','sample_type_group1','sample_type_group2',
              'sample_type_group3','sample_type_group4','fermented',
              'raw_processed','processed_method','ndb_number']
with open(f"{OUT}/food_samples_labels.tsv", 'w', newline='') as f:
    writer = csv.writer(f, delimiter='\t')
    writer.writerow(LABEL_COLS)
    for fn in samples_food:
        writer.writerow([meta[fn].get(c,'').strip() for c in LABEL_COLS])
print(f"  Saved food_samples_labels.tsv ({len(samples_food)} rows)")

# ── 6. PCA visualization ──────────────────────────────────────────────────────
print("\nStep 6: PCA visualization...")
try:
    from sklearn.decomposition import TruncatedSVD
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # TruncatedSVD works directly on sparse matrix (no centering needed)
    svd = TruncatedSVD(n_components=50, random_state=42)
    X_svd = svd.fit_transform(mat_filtered)
    explained = svd.explained_variance_ratio_
    print(f"  PC1+PC2 explained variance: {explained[:2].sum():.2%}")
    print(f"  Top 10 PC cumulative: {explained[:10].sum():.2%}")

    # Color by group1
    group1_labels = [meta[fn]['sample_type_group1'].strip() for fn in samples_food]
    unique_g1 = sorted(set(group1_labels))
    cmap = plt.cm.get_cmap('tab10', len(unique_g1))
    color_map = {g: cmap(i) for i, g in enumerate(unique_g1)}

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # PC1 vs PC2
    for g in unique_g1:
        idx = [i for i, l in enumerate(group1_labels) if l == g]
        axes[0].scatter(X_svd[idx, 0], X_svd[idx, 1], c=[color_map[g]],
                        label=g, alpha=0.5, s=10)
    axes[0].set_xlabel(f'PC1 ({explained[0]:.1%})')
    axes[0].set_ylabel(f'PC2 ({explained[1]:.1%})')
    axes[0].set_title('PCA: Food Chemical Space (PC1 vs PC2)')
    axes[0].legend(fontsize=7, markerscale=2)

    # Scree plot
    axes[1].bar(range(1, 21), explained[:20] * 100)
    axes[1].set_xlabel('Principal Component')
    axes[1].set_ylabel('Explained Variance (%)')
    axes[1].set_title('Scree Plot (Top 20 PCs)')

    plt.tight_layout()
    plt.savefig(f"{OUT}/pca_food_chemical_space.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved pca_food_chemical_space.png")

    # Save SVD embedding for downstream use
    np.save(f"{OUT}/pca_embedding_50.npy", X_svd)
    print(f"  Saved pca_embedding_50.npy")

except ImportError as e:
    print(f"  Skipping PCA: {e}")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n=== Preprocessing Summary ===")
print(f"  Food samples:          {len(samples_food)}")
print(f"  Features (filtered):   {mat_filtered.shape[1]}")
print(f"  Non-zero entries:      {mat_filtered.nnz}")
print(f"  Matrix density:        {mat_filtered.nnz/(mat_filtered.shape[0]*mat_filtered.shape[1]):.4%}")
print(f"  Samples with ndb:      {sum(1 for fn in samples_food if meta[fn]['ndb_number'].strip() not in ('','not entered','not collected','not provided'))}")
print(f"  Fermented samples:     {fermented.get('yes',0)}")
print(f"  Non-fermented samples: {fermented.get('no',0)}")
