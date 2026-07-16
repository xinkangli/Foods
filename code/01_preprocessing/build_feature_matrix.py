"""
Build sample × feature presence/absence matrix from GNPS molecular network.

Inputs:
  - METABOLOMICS-SNETS-V2-...-main.tsv  (113,278 molecular features)
  - 11442_foodomics_multiproject_metadata.txt  (3,779 samples)

Output:
  - data/GNPS_FoodOmics/feature_matrix.npz   (scipy sparse, samples × features)
  - data/GNPS_FoodOmics/feature_matrix_samples.txt  (sample filenames, row index)
  - data/GNPS_FoodOmics/feature_matrix_features.txt (cluster indices, col index)
  - data/GNPS_FoodOmics/feature_matrix_metadata.tsv (sample metadata joined)
"""

import csv
import numpy as np
from scipy import sparse
import os

DATA = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
NETWORK_FILE = f"{DATA}/METABOLOMICS-SNETS-V2-9a90bd12-view_all_clusters_withID_beta-main.tsv"
METADATA_FILE = f"{DATA}/11442_foodomics_multiproject_metadata.txt"

print("Step 1: Loading metadata sample list...")
samples = []  # ordered list of filenames
sample_idx = {}
meta_rows = {}
with open(METADATA_FILE) as f:
    reader = csv.DictReader(f, delimiter='\t')
    meta_cols = None
    for row in reader:
        fn = row['filename'].strip()
        if fn and fn not in sample_idx:
            sample_idx[fn] = len(samples)
            samples.append(fn)
            meta_rows[fn] = row
        if meta_cols is None:
            meta_cols = list(row.keys())

print(f"  Samples: {len(samples)}")

print("Step 2: Loading molecular network features...")
features = []      # ordered list of cluster indices
feature_idx = {}
# also store feature metadata
feature_meta = {}

rows_data = []  # (sample_i, feature_j) pairs

with open(NETWORK_FILE) as f:
    reader = csv.DictReader(f, delimiter='\t')
    for net_row in reader:
        cluster_id = net_row['cluster index'].strip()
        if not cluster_id:
            continue

        # register feature
        if cluster_id not in feature_idx:
            feature_idx[cluster_id] = len(features)
            features.append(cluster_id)
            feature_meta[cluster_id] = {
                'cluster_index': cluster_id,
                'parent_mass': net_row.get('parent mass', ''),
                'precursor_charge': net_row.get('precursor charge', ''),
                'rt_mean': net_row.get('RTMean', ''),
                'library_id': net_row.get('LibraryID', ''),
                'smiles': net_row.get('Smiles', ''),
                'mq_score': net_row.get('MQScore', ''),
                'component_index': net_row.get('componentindex', ''),
                'sum_intensity': net_row.get('sum(precursor intensity)', ''),
                'n_spectra': net_row.get('number of spectra', ''),
            }

        fj = feature_idx[cluster_id]

        # find which samples contain this feature
        unique_sources = net_row.get('UniqueFileSources', '').strip()
        if not unique_sources:
            continue
        for fn in unique_sources.split('|'):
            fn = fn.strip()
            if fn in sample_idx:
                rows_data.append((sample_idx[fn], fj))

print(f"  Features: {len(features)}")
print(f"  Sample-feature pairs: {len(rows_data)}")

print("Step 3: Building sparse matrix...")
if rows_data:
    row_arr = np.array([r for r, c in rows_data], dtype=np.int32)
    col_arr = np.array([c for r, c in rows_data], dtype=np.int32)
    data_arr = np.ones(len(rows_data), dtype=np.uint8)
    mat = sparse.csr_matrix(
        (data_arr, (row_arr, col_arr)),
        shape=(len(samples), len(features))
    )
    # deduplicate (same sample-feature pair from multiple mzXML)
    mat.data = np.ones(len(mat.data), dtype=np.uint8)
else:
    mat = sparse.csr_matrix((len(samples), len(features)), dtype=np.uint8)

print(f"  Matrix shape: {mat.shape}")
print(f"  Non-zero entries: {mat.nnz}")
print(f"  Density: {mat.nnz / (mat.shape[0] * mat.shape[1]):.4%}")

print("Step 4: Saving outputs...")
sparse.save_npz(f"{DATA}/feature_matrix.npz", mat)
print(f"  Saved feature_matrix.npz")

with open(f"{DATA}/feature_matrix_samples.txt", 'w') as f:
    for s in samples:
        f.write(s + '\n')
print(f"  Saved feature_matrix_samples.txt ({len(samples)} samples)")

with open(f"{DATA}/feature_matrix_features.txt", 'w') as f:
    # header
    f.write('\t'.join(['cluster_index','parent_mass','precursor_charge',
                       'rt_mean','library_id','smiles','mq_score',
                       'component_index','sum_intensity','n_spectra']) + '\n')
    for fid in features:
        fm = feature_meta[fid]
        f.write('\t'.join([
            fm['cluster_index'], fm['parent_mass'], fm['precursor_charge'],
            fm['rt_mean'], fm['library_id'], fm['smiles'], fm['mq_score'],
            fm['component_index'], fm['sum_intensity'], fm['n_spectra']
        ]) + '\n')
print(f"  Saved feature_matrix_features.txt ({len(features)} features)")

# Save metadata aligned to matrix row order
KEY_COLS = [
    'filename', 'sample_name', 'sample_type_common',
    'sample_type_group1', 'sample_type_group2', 'sample_type_group3',
    'sample_type_group4', 'sample_type_group5', 'sample_type_group6',
    'fermented', 'raw_processed', 'processed_method',
    'ndb_number', 'Main.food.description', 'botanical_family',
    'animal_source', 'geo_loc_name', 'organic',
    'simple_complex', 'qemistree_group'
]
with open(f"{DATA}/feature_matrix_metadata.tsv", 'w') as f:
    writer = csv.writer(f, delimiter='\t')
    writer.writerow(KEY_COLS)
    for s in samples:
        row = meta_rows[s]
        writer.writerow([row.get(c, '').strip() for c in KEY_COLS])
print(f"  Saved feature_matrix_metadata.tsv ({len(samples)} rows, {len(KEY_COLS)} cols)")

print("\nDone. Summary:")
print(f"  Samples (rows):   {mat.shape[0]}")
print(f"  Features (cols):  {mat.shape[1]}")
print(f"  Non-zero:         {mat.nnz}")
print(f"  Density:          {mat.nnz / (mat.shape[0] * mat.shape[1]):.4%}")

# Quick label check
import collections
label_counts = collections.Counter()
for s in samples:
    label_counts[meta_rows[s].get('sample_type_group1','').strip()] += 1
print("\n  Label distribution (sample_type_group1):")
for k, v in label_counts.most_common(10):
    print(f"    {v:4d}  {k}")
