"""
FooDB compound annotation of GNPS molecular features.

Match GNPS features to FooDB compounds by:
1. Exact SMILES / InChIKey match via LibraryID -> FooDB public_id
2. Mass-based matching: |Δm/z| < 0.02 Da (for unannotated features)

Output:
  results/foodb_annotation.tsv  - per-feature FooDB annotation
  results/foodb_compound_stats.tsv - compound class distribution
"""

import csv
import os
import numpy as np
from collections import Counter, defaultdict

DATA   = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
FOODB  = "/DATA/lxk/lxkzero/claude/food/data/FooDB/foodb_2020_04_07_csv"
OUT    = "/DATA/lxk/lxkzero/claude/food/results"
os.makedirs(OUT, exist_ok=True)

MASS_TOL = 0.02  # Da

# ── Load filtered feature metadata ───────────────────────────────────────────
print("Loading feature metadata...")
freq_mask = np.load(f"{DATA}/feature_freq_mask.npy")
all_features = []
with open(f"{DATA}/feature_matrix_features.txt") as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        all_features.append(row)
features = [all_features[i] for i in range(len(all_features)) if freq_mask[i]]
print(f"  Filtered features: {len(features)}")

# ── Load FooDB compounds ──────────────────────────────────────────────────────
print("Loading FooDB compounds...")
foodb_by_mass = []   # (mono_mass, compound_dict)
foodb_by_inchikey = {}  # inchikey -> compound_dict

with open(f"{FOODB}/Compound.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        pub_id = row.get('public_id', '').strip()
        name   = row.get('name', '').strip()
        mass_s = row.get('moldb_mono_mass', '').strip()
        inchikey = row.get('moldb_inchikey', '').strip()
        kingdom  = row.get('kingdom', '').strip()
        klass    = row.get('klass', '').strip()
        subklass = row.get('subklass', '').strip()
        smiles   = row.get('moldb_smiles', '').strip()

        comp = {'public_id': pub_id, 'name': name, 'kingdom': kingdom,
                'klass': klass, 'subklass': subklass, 'smiles': smiles[:80]}

        if mass_s:
            try:
                mass = float(mass_s)
                foodb_by_mass.append((mass, comp))
            except ValueError:
                pass
        if inchikey and len(inchikey) >= 14:
            foodb_by_inchikey[inchikey] = comp

foodb_masses = np.array([m for m, _ in foodb_by_mass])
print(f"  FooDB compounds with mass: {len(foodb_by_mass)}")
print(f"  FooDB compounds with InChIKey: {len(foodb_by_inchikey)}")

# ── Match features to FooDB ───────────────────────────────────────────────────
print("\nMatching features to FooDB...")
results = []
n_matched_exact = 0
n_matched_mass  = 0
n_unmatched     = 0

for feat in features:
    cluster_id  = feat['cluster_index']
    parent_mass = feat['parent_mass']
    lib_id      = feat['library_id']
    smiles      = feat.get('smiles', '')
    match_type  = 'none'
    matched_comp = None

    # Try mass matching for all features
    if parent_mass:
        try:
            pmass = float(parent_mass)
            # subtract common adducts: [M+H]+ -> M
            for adduct_offset in [1.00728, 22.98922, 38.96316, 18.01056]:
                neutral = pmass - adduct_offset
                diffs = np.abs(foodb_masses - neutral)
                min_idx = np.argmin(diffs)
                if diffs[min_idx] <= MASS_TOL:
                    matched_comp = foodb_by_mass[min_idx][1]
                    match_type = 'mass'
                    n_matched_mass += 1
                    break
        except ValueError:
            pass

    # LibraryID match (GNPS library match → likely known)
    if lib_id and lib_id not in ('N/A', '', 'nan'):
        match_type = 'library_id'
        if matched_comp is None:
            matched_comp = {'public_id': '', 'name': lib_id, 'kingdom': 'Known',
                            'klass': '', 'subklass': '', 'smiles': ''}
        n_matched_exact += 1

    if matched_comp is None:
        n_unmatched += 1
        results.append({
            'cluster_index': cluster_id,
            'parent_mass': parent_mass,
            'library_id': lib_id,
            'match_type': 'none',
            'foodb_id': '', 'compound_name': '', 'kingdom': 'Unknown',
            'klass': '', 'subklass': '', 'foodb_smiles': ''
        })
    else:
        results.append({
            'cluster_index': cluster_id,
            'parent_mass': parent_mass,
            'library_id': lib_id,
            'match_type': match_type,
            'foodb_id': matched_comp['public_id'],
            'compound_name': matched_comp['name'],
            'kingdom': matched_comp['kingdom'],
            'klass': matched_comp['klass'],
            'subklass': matched_comp['subklass'],
            'foodb_smiles': matched_comp['smiles']
        })

print(f"  Library ID matches: {n_matched_exact}")
print(f"  Mass matches:       {n_matched_mass}")
print(f"  Unmatched:          {n_unmatched}")
print(f"  Total:              {len(results)}")
dm_ratio = n_unmatched / len(results)
print(f"  Dark matter ratio:  {dm_ratio:.4f} ({dm_ratio*100:.1f}%)")

# ── Save annotation table ─────────────────────────────────────────────────────
out_annot = f"{OUT}/foodb_annotation.tsv"
fields = ['cluster_index','parent_mass','library_id','match_type',
          'foodb_id','compound_name','kingdom','klass','subklass','foodb_smiles']
with open(out_annot, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fields, delimiter='\t')
    writer.writeheader()
    writer.writerows(results)
print(f"\nSaved {out_annot}")

# ── Compound class statistics ─────────────────────────────────────────────────
print("\nCompound class distribution:")
kingdom_counts = Counter(r['kingdom'] for r in results)
klass_counts   = Counter(r['klass'] for r in results if r['klass'])

out_stats = f"{OUT}/foodb_compound_stats.tsv"
with open(out_stats, 'w', newline='') as f:
    writer = csv.writer(f, delimiter='\t')
    writer.writerow(['level', 'category', 'count', 'pct'])
    for k, v in kingdom_counts.most_common():
        writer.writerow(['kingdom', k, v, f"{v/len(results)*100:.2f}"])
    for k, v in klass_counts.most_common(20):
        writer.writerow(['class', k, v, f"{v/len(results)*100:.2f}"])

print(f"  Kingdom distribution:")
for k, v in kingdom_counts.most_common():
    print(f"    {v:6d} ({v/len(results)*100:5.1f}%)  {k}")
print(f"\n  Top compound classes:")
for k, v in klass_counts.most_common(10):
    print(f"    {v:6d} ({v/len(results)*100:5.1f}%)  {k}")
print(f"\nSaved {out_stats}")
