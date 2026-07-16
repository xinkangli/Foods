"""
Join USDA FoodData Central nutrition data to GNPS sample metadata via ndb_number.

Pipeline:
  ndb_number (metadata)
    -> sr_legacy_food.csv (NDB -> fdc_id)
    -> food_nutrient.csv  (fdc_id -> nutrient amounts)
    -> nutrient.csv       (nutrient_id -> name/unit)

Target nutrients for modeling (Task 3):
  1003  Protein (g)
  1004  Total lipid / Fat (g)
  1005  Carbohydrate, by difference (g)
  1008  Energy (kcal)
  1063  Sugars, Total (g)
  1079  Fiber, total dietary (g)
  1085  Total fat NLEA (g)

Output:
  data/GNPS_FoodOmics/sample_nutrition_labels.tsv
    columns: filename, ndb_number, fdc_id, food_description,
             energy_kcal, protein_g, fat_g, carb_g, sugar_g, fiber_g
"""

import csv
import os

DATA_GNPS = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
USDA = "/DATA/lxk/lxkzero/claude/food/data/USDA_FoodData/FoodData_Central_csv_2024-10-31"

TARGET_NUTRIENTS = {
    '1003': 'protein_g',
    '1004': 'fat_g',
    '1005': 'carb_g',
    '1008': 'energy_kcal',
    '1063': 'sugar_g',
    '1079': 'fiber_g',
}

print("Step 1: Loading metadata ndb_numbers...")
samples = []  # (filename, ndb_number)
with open(f"{DATA_GNPS}/feature_matrix_metadata.tsv") as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        ndb = row['ndb_number'].strip()
        samples.append((row['filename'], ndb, row.get('Main.food.description', '')))

ndb_set = set(s[1] for s in samples if s[1] and s[1] not in ('not entered','not collected','not provided',''))
print(f"  Total samples: {len(samples)}, with ndb_number: {len([s for s in samples if s[1] in ndb_set])}")
print(f"  Unique ndb numbers: {len(ndb_set)}")

print("Step 2: Building NDB -> fdc_id map from sr_legacy_food.csv...")
ndb_to_fdc = {}
with open(f"{USDA}/sr_legacy_food.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        ndb = row['NDB_number'].strip()
        fdc = row['fdc_id'].strip()
        if ndb in ndb_set:
            ndb_to_fdc[ndb] = fdc

print(f"  Mapped {len(ndb_to_fdc)} / {len(ndb_set)} ndb numbers to fdc_id")

fdc_set = set(ndb_to_fdc.values())

print("Step 3: Loading food descriptions from food.csv...")
fdc_desc = {}
with open(f"{USDA}/food.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        fdc = row['fdc_id'].strip()
        if fdc in fdc_set:
            fdc_desc[fdc] = row['description'].strip()

print(f"  Got descriptions for {len(fdc_desc)} foods")

print("Step 4: Extracting target nutrients from food_nutrient.csv...")
print("  (This may take a while — 26M rows)")
fdc_nutrients = {fdc: {} for fdc in fdc_set}
chunk = 0
with open(f"{USDA}/food_nutrient.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        fdc = row['fdc_id'].strip()
        if fdc not in fdc_set:
            continue
        nid = row['nutrient_id'].strip()
        if nid in TARGET_NUTRIENTS:
            amount = row['amount'].strip()
            col = TARGET_NUTRIENTS[nid]
            # keep first (highest quality) entry
            if col not in fdc_nutrients[fdc]:
                fdc_nutrients[fdc][col] = amount
        chunk += 1
        if chunk % 5000000 == 0:
            print(f"  ...processed {chunk//1000000}M rows")

print(f"  Done. Foods with any nutrient data: {sum(1 for v in fdc_nutrients.values() if v)}")

print("Step 5: Writing output...")
COLS = ['filename', 'ndb_number', 'fdc_id', 'food_description',
        'energy_kcal', 'protein_g', 'fat_g', 'carb_g', 'sugar_g', 'fiber_g']

out_path = f"{DATA_GNPS}/sample_nutrition_labels.tsv"
n_matched = 0
with open(out_path, 'w', newline='') as f:
    writer = csv.writer(f, delimiter='\t')
    writer.writerow(COLS)
    for filename, ndb, desc in samples:
        fdc = ndb_to_fdc.get(ndb, '')
        nutrients = fdc_nutrients.get(fdc, {}) if fdc else {}
        food_desc = fdc_desc.get(fdc, desc)
        row = [
            filename, ndb, fdc, food_desc,
            nutrients.get('energy_kcal', ''),
            nutrients.get('protein_g', ''),
            nutrients.get('fat_g', ''),
            nutrients.get('carb_g', ''),
            nutrients.get('sugar_g', ''),
            nutrients.get('fiber_g', ''),
        ]
        writer.writerow(row)
        if fdc and nutrients:
            n_matched += 1

print(f"  Saved {out_path}")
print(f"  Samples with full nutrition data: {n_matched} / {len(samples)}")

# Show a few example rows
print("\nSample rows:")
with open(out_path) as f:
    reader = csv.DictReader(f, delimiter='\t')
    count = 0
    for row in reader:
        if row['energy_kcal']:
            print(f"  {row['filename'][:30]:30s}  ndb={row['ndb_number']:6s}  "
                  f"energy={row['energy_kcal']:6s}kcal  protein={row['protein_g']:5s}g  "
                  f"fat={row['fat_g']:5s}g  carb={row['carb_g']:5s}g")
            count += 1
            if count >= 5:
                break
