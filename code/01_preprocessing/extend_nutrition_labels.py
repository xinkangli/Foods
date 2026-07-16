"""
Extend USDA nutrition label coverage via fuzzy name matching.

Current: 562 samples matched via ndb_number (290 unique foods)
Goal: extend coverage using Main.food.description + food category text matching

Strategy:
1. For unmatched samples, use Main.food.description to fuzzy-match USDA food.description
2. Also try sample_type_common -> USDA food_category mapping
3. Output extended nutrition labels with match_method column
"""

import csv
import os
import re
from difflib import SequenceMatcher

DATA = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
USDA = "/DATA/lxk/lxkzero/claude/food/data/USDA_FoodData/FoodData_Central_csv_2024-10-31"

TARGET_NUTRIENTS = {
    '1003': 'protein_g',
    '1004': 'fat_g',
    '1005': 'carb_g',
    '1008': 'energy_kcal',
    '1063': 'sugar_g',
    '1079': 'fiber_g',
}

# ── Load existing nutrition labels ────────────────────────────────────────────
print("Step 1: Loading existing nutrition labels...")
existing = {}
with open(f"{DATA}/sample_nutrition_labels.tsv") as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        existing[row['filename']] = row

matched = {fn: r for fn, r in existing.items() if r['energy_kcal']}
unmatched = {fn: r for fn, r in existing.items() if not r['energy_kcal']}
print(f"  Already matched: {len(matched)}, unmatched: {len(unmatched)}")

# ── Load food metadata for unmatched samples ──────────────────────────────────
print("Step 2: Loading sample metadata for unmatched samples...")
sample_meta = {}
with open(f"{DATA}/feature_matrix_metadata.tsv") as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        fn = row['filename']
        if fn in unmatched:
            sample_meta[fn] = row

# ── Load USDA SR legacy food descriptions ────────────────────────────────────
print("Step 3: Loading USDA SR legacy food reference (7793 entries)...")
usda_foods = {}  # fdc_id -> {description, ndb_number}
with open(f"{USDA}/sr_legacy_food.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        usda_foods[row['fdc_id']] = {'ndb_number': row['NDB_number']}

with open(f"{USDA}/food.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row['fdc_id'] in usda_foods:
            usda_foods[row['fdc_id']]['description'] = row['description'].lower().strip()

# Build lookup list
usda_list = [(fdc, v['description'], v['ndb_number'])
             for fdc, v in usda_foods.items() if 'description' in v]
print(f"  USDA SR legacy foods: {len(usda_list)}")

# ── Load USDA nutrient data for all SR legacy foods ───────────────────────────
print("Step 4: Extracting nutrients for all SR legacy foods...")
all_fdc = set(fdc for fdc, _, _ in usda_list)
fdc_nutrients = {fdc: {} for fdc in all_fdc}
with open(f"{USDA}/food_nutrient.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        fdc = row['fdc_id']
        if fdc not in fdc_nutrients:
            continue
        nid = row['nutrient_id']
        if nid in TARGET_NUTRIENTS:
            col = TARGET_NUTRIENTS[nid]
            if col not in fdc_nutrients[fdc]:
                fdc_nutrients[fdc][col] = row['amount']
print(f"  Done")

def normalize(s):
    s = s.lower().strip()
    s = re.sub(r'[,;\(\)\[\]]', ' ', s)
    s = re.sub(r'\s+', ' ', s)
    return s

def best_match(query, candidates, threshold=0.55):
    """Return (fdc_id, score, matched_desc) for best fuzzy match."""
    q = normalize(query)
    if not q or q in ('not entered', 'not collected', 'not provided', 'nan', ''):
        return None, 0, ''
    best_score = 0
    best_fdc = None
    best_desc = ''
    # Exact substring match first
    for fdc, desc, ndb in candidates:
        if q in desc or desc in q:
            return fdc, 1.0, desc
    # Fuzzy match
    for fdc, desc, ndb in candidates:
        score = SequenceMatcher(None, q, desc).ratio()
        if score > best_score:
            best_score = score
            best_fdc = fdc
            best_desc = desc
    if best_score >= threshold:
        return best_fdc, best_score, best_desc
    return None, best_score, ''

# ── Fuzzy match unmatched samples ─────────────────────────────────────────────
print(f"\nStep 5: Fuzzy matching {len(unmatched)} unmatched samples...")
new_matches = {}
no_match = 0

for fn, row in unmatched.items():
    smeta = sample_meta.get(fn, {})
    # Try different description sources in priority order
    queries = [
        row.get('food_description', ''),
        smeta.get('Main.food.description', ''),
        smeta.get('sample_type_common', ''),
    ]
    best_fdc = None
    best_score = 0
    best_desc = ''
    best_query = ''
    for q in queries:
        if not q or q.strip() in ('', 'not entered', 'not collected', 'not provided'):
            continue
        fdc, score, desc = best_match(q, usda_list)
        if fdc and score > best_score:
            best_fdc = fdc
            best_score = score
            best_desc = desc
            best_query = q

    if best_fdc and best_score >= 0.55:
        nutrients = fdc_nutrients.get(best_fdc, {})
        if nutrients.get('energy_kcal'):
            new_matches[fn] = {
                'fdc_id': best_fdc,
                'match_score': best_score,
                'matched_desc': best_desc,
                'query': best_query,
                'nutrients': nutrients
            }
    else:
        no_match += 1

print(f"  New matches via fuzzy: {len(new_matches)}")
print(f"  Still unmatched: {no_match}")

# Sample fuzzy matches for QC
print("\n  Sample fuzzy matches (top 10 by score):")
sorted_matches = sorted(new_matches.items(), key=lambda x: x[1]['match_score'], reverse=True)
for fn, m in sorted_matches[:10]:
    print(f"    score={m['match_score']:.3f}  query='{m['query'][:35]}' -> '{m['matched_desc'][:40]}'")

# ── Write extended nutrition labels ──────────────────────────────────────────
print("\nStep 6: Writing extended nutrition labels...")
COLS = ['filename', 'ndb_number', 'fdc_id', 'food_description',
        'energy_kcal', 'protein_g', 'fat_g', 'carb_g', 'sugar_g', 'fiber_g',
        'match_method', 'match_score']

out_path = f"{DATA}/sample_nutrition_labels_extended.tsv"
total_matched = 0
with open(out_path, 'w', newline='') as f:
    writer = csv.writer(f, delimiter='\t')
    writer.writerow(COLS)
    for fn, orig in existing.items():
        if orig['energy_kcal']:
            writer.writerow([
                fn, orig['ndb_number'], orig['fdc_id'], orig['food_description'],
                orig['energy_kcal'], orig['protein_g'], orig['fat_g'],
                orig['carb_g'], orig['sugar_g'], orig['fiber_g'],
                'ndb_exact', '1.0'
            ])
            total_matched += 1
        elif fn in new_matches:
            m = new_matches[fn]
            n = m['nutrients']
            writer.writerow([
                fn, '', m['fdc_id'], m['matched_desc'],
                n.get('energy_kcal',''), n.get('protein_g',''), n.get('fat_g',''),
                n.get('carb_g',''), n.get('sugar_g',''), n.get('fiber_g',''),
                'fuzzy_name', f"{m['match_score']:.3f}"
            ])
            total_matched += 1
        else:
            writer.writerow([fn, orig['ndb_number'], '', '', '', '', '', '', '', '', 'none', ''])

print(f"  Saved {out_path}")
print(f"  Total samples with nutrition: {total_matched} / {len(existing)}")
print(f"  Coverage: {total_matched/len(existing)*100:.1f}%")
