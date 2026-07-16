"""
Task 4: Fix FooDB mass matching.
Problem: description field contains unescaped commas, causing column shift
when using csv.DictReader. pandas handles quoted fields correctly.
"""

import numpy as np
import csv
import os

DATA    = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
FOODB   = "/DATA/lxk/lxkzero/claude/food/data/FooDB/foodb_2020_04_07_csv"
OUT     = "/DATA/lxk/lxkzero/claude/food/results"
PPM_TOL = 10   # ppm tolerance for mass matching
ADDUCTS = {'[M+H]+': 1.00728, '[M+Na]+': 22.98922, '[M-H]-': -1.00728}

# ── Load FooDB compounds with pandas ─────────────────────────────────────────
print("Loading FooDB Compound.csv with csv.reader (proper quoting)...")
# The CSV has a column-shift bug: starting from col 4, data is offset by 1.
# Actual column positions (0-indexed):
#   [1]=public_id  [2]=name  [7]=smiles  [9]=mono_mass(ACTUAL)
#   [10]=inchikey  [12]=kingdom  [13]=superklass  [14]=klass  [15]=subklass
foodb_records = []
foodb_masses  = []
with open(f"{FOODB}/Compound.csv") as f:
    reader = csv.reader(f, quotechar='"', skipinitialspace=True)
    next(reader)  # skip header
    for row in reader:
        if len(row) < 16:
            continue
        mass_s = row[9].strip()
        try:
            mass = float(mass_s)
        except ValueError:
            continue
        foodb_records.append({
            'public_id':   row[1].strip(),
            'name':        row[2].strip(),
            'smiles':      row[7].strip(),
            'inchikey':    row[10].strip(),
            'mono_mass':   mass_s,
            'kingdom':     row[12].strip(),
            'superklass':  row[13].strip(),
            'klass':       row[14].strip(),
            'subklass':    row[15].strip() if len(row) > 15 else '',
        })
        foodb_masses.append(mass)

foodb_masses = np.array(foodb_masses)
print(f"  Compounds with valid mass: {len(foodb_records)}")

# ── Load GNPS features ────────────────────────────────────────────────────────
print("\nLoading GNPS features...")
freq_mask    = np.load(f"{DATA}/feature_freq_mask.npy")
all_features = []
with open(f"{DATA}/feature_matrix_features.txt") as f:
    for row in csv.DictReader(f, delimiter='\t'):
        all_features.append(row)
features = [all_features[i] for i in range(len(all_features)) if freq_mask[i]]
print(f"  Features: {len(features)}")

# ── Mass matching ─────────────────────────────────────────────────────────────
print("\nRunning mass matching...")
n_library = 0
n_mass    = 0
results   = []

for feat in features:
    lib_id = feat.get('library_id', 'N/A')
    match_type = 'none'
    matched = {}

    # Try LibraryID → FooDB name match first
    if lib_id not in ('N/A', '', 'nan'):
        n_library += 1
        name_matches = [r for r in foodb_records if r['name'].lower() == lib_id.lower()]
        if name_matches:
            matched = name_matches[0]
            match_type = 'library_name'

    # Try mass matching for all features
    pm = feat.get('parent_mass', '')
    if pm and match_type == 'none':
        try:
            pmass = float(pm)
            best_ppm = PPM_TOL + 1
            best_comp = None
            for adduct, offset in ADDUCTS.items():
                neutral = pmass - offset
                ppm_errs = np.abs(foodb_masses - neutral) / neutral * 1e6
                min_idx  = int(np.argmin(ppm_errs))
                if ppm_errs[min_idx] < best_ppm:
                    best_ppm  = ppm_errs[min_idx]
                    best_comp   = foodb_records[min_idx]
                    best_adduct = adduct
            if best_comp is not None:
                matched    = best_comp
                match_type = f'mass_{best_adduct}'
                n_mass    += 1
        except (ValueError, ZeroDivisionError):
            pass

    results.append({
        'cluster_index':  feat.get('cluster_index', ''),
        'parent_mass':    feat.get('parent_mass', ''),
        'rt_mean':        feat.get('rt_mean', ''),
        'library_id':     lib_id,
        'match_type':     match_type,
        'foodb_id':       matched.get('public_id', ''),
        'foodb_name':     matched.get('name', ''),
        'foodb_mass':     matched.get('mono_mass', ''),
        'foodb_kingdom':  matched.get('kingdom', ''),
        'foodb_klass':    matched.get('klass', ''),
        'foodb_subklass': matched.get('subklass', ''),
        'foodb_smiles':   matched.get('smiles', '')[:80] if matched.get('smiles') else '',
        'annotation_status': 'known' if lib_id not in ('N/A','','nan') else 'dark_matter',
    })

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = f"{OUT}/foodb_annotation_fixed.tsv"
keys = list(results[0].keys())
with open(out_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys, delimiter='\t')
    w.writeheader(); w.writerows(results)

n_matched = sum(1 for r in results if r['match_type'] != 'none')
print(f"\nResults:")
print(f"  Total features:      {len(results)}")
print(f"  Library name match:  {n_library}")
print(f"  Mass match (new):    {n_mass}")
print(f"  Total annotated:     {n_matched}  ({n_matched/len(results)*100:.1f}%)")
print(f"  Dark matter:         {len(results)-n_matched}  ({(len(results)-n_matched)/len(results)*100:.1f}%)")
print(f"\nSaved: {out_path}")

# Kingdom distribution of matched
from collections import Counter
kingdoms = Counter(r['foodb_kingdom'] for r in results if r['match_type'] != 'none' and r['foodb_kingdom'])
print("\nTop FooDB kingdoms in matched features:")
for k, v in kingdoms.most_common(8):
    print(f"  {k}: {v}")
