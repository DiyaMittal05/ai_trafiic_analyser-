# Traffic Demand Prediction

## Problem Statement

Cities worldwide are turning to AI-powered solutions to tackle traffic congestion. The core challenge is to understand travel demand and patterns within urban areas. This project builds a system that predicts **normalized ride-hail demand** across locations and time slots using geohash, road, and weather data.

**Task:** Predict the `demand` column for 41,778 test records.

**Evaluation Metric:**
```
score = max(0, 100 * R2(actual, predicted))
```

**Dataset:**
- `train.csv`: 77,299 rows x 11 columns
- `test.csv`: 41,778 rows x 10 columns
- `sample_submission.csv`: 5 x 2

**Columns:**
| Column | Description |
|--------|-------------|
| Index | Unique datapoint ID |
| geohash | Geographic location hash |
| day | Day of recording (48, 49) |
| timestamp | Time of day (H:MM format, 15-min intervals) |
| RoadType | Type of road (Residential, Street, Highway) |
| NumberofLanes | Number of lanes |
| LargeVehicles | Allowed / Not Allowed |
| Landmarks | Yes / No |
| Temperature | Temperature reading |
| Weather | Sunny, Rainy, Foggy, Snowy |
| demand | **Target** — normalized traffic demand |

---

## Key Data Insight

- **Train contains days 48 and 49** (48: 69,427 rows, 49: 7,872 rows)
- **Test contains only day 49** (41,778 rows)
- Day 48 is the "historical" day. Day 49 is the "prediction" day.
- **Critical finding:** Training on day 49 data causes leakage and overfitting. The honest validation split is **train on day 48, validate on day 49**.
- This time-aware split changed everything: validation score jumped from ~55 to ~69.

---

## Solution Architecture

### 1. Feature Engineering

**Time Features:**
- Parse `timestamp` into `hour`, `minute`, `time_slot` (0-95 for 15-min blocks)
- Cyclical sin/cos encodings for hour, minute, time_slot (so 23:45 is close to 00:00)

**Geohash Features:**
- Decode geohash to approximate `lat` / `lon` using pygeohash
- Hierarchical prefixes: `geohash_4`, `geohash_3`, `geohash_2`

**Historical Demand Statistics (computed from day 48 only — no leakage):**
- `gh_mean`: per-geohash mean demand
- `gh_std`: per-geohash std demand
- `gh_slot_mean`: per-geohash x time_slot mean demand
- `gh4_slot_mean`: per-geohash_4 x time_slot mean demand
- `gh3_slot_mean`: per-geohash_3 x time_slot mean demand
- Hierarchical fallback: geohash → geohash_4 → geohash_3 → global mean

**Imputation (hierarchical, no leakage):**
- `Temperature`: median by geohash_4 + day, then geohash_3 + day, then global
- `RoadType`: mode per geohash, then global mode
- `Weather`: mode per geohash, then global mode

**Categorical Encodings:**
- Binary flags: `LargeVehicles_flag`, `Landmarks_flag`
- One-hot encoding: `RoadType`, `Weather`

**Interaction Features:**
- `lanes_x_landmarks`, `lanes_x_largeveh`, `lat_x_lon`, `hour_x_lanes`, `temp_x_hour`
- Frequency encoding: `slot_geohash4_freq`

**Total features: 33**

---

### 2. Model

**Algorithm:** LightGBM (gradient boosting)

**Why LightGBM:**
- Handles mixed categorical/numeric features well
- Leaf-wise growth with early stopping
- Fast training on tabular data

**Training Strategy:**
- **Train ONLY on day 48** (69,427 rows)
- **Validate on day 49** (7,872 rows) — honest time-aware split
- Early stopping (100 rounds) to prevent overfitting

**Hyperparameter Search:**
- 15 models with varied configurations:
  - `num_leaves`: 180-220
  - `feature_fraction`: 0.55-0.65
  - `bagging_fraction`: 0.55-0.65
  - `learning_rate`: 0.015-0.025
  - `reg_alpha/lambda`: 0.5-1.5
  - Different seeds for diversity

**Ensemble:**
- Simple average of top 5 models by validation R2
- No weighted average — proven to work best

---

### 3. Validation & Results

| Version | Approach | Validation Score |
|---------|----------|------------------|
| v1 | Train on day 48+49, retrain on full | 55.14 |
| v2 | KFold TE, more features | 51-52 |
| v3 | Day-48-only, simple features | 64.88 |
| v4 | Day-48-only, more features | 63.29 |
| v5 | Day-48-only, broader tuning | 66.10 |
| v6 | Day-48-only, focused tuning | 66.90 |
| **v7** | **Day-48-only, aggressive subsampling** | **69.22** |
| v8 | CatBoost + stacking (aggressive) | 82.67 (overfit) |
| v9 | Dampened stack | 78.53 (overfit) |

**Key Lesson:** Validation score ≠ platform score. v7's validation score of 69.22 was the most honest and translated best to the actual test set. Stacking pushed validation to 82+ but overfit.

**Best Single Model (v7):**
- `num_leaves=200`, `learning_rate=0.02`
- `feature_fraction=0.55`, `bagging_fraction=0.55`
- `reg_alpha=1.0`, `reg_lambda=1.0`
- seed: 4472
- Validation R2: 0.6922

**Top 5 Ensemble:**
- Models: 3, 8, 13, 11, 1 (by validation score)
- Test demand mean: 0.113
- Test demand range: 0.0048 to 0.987

---

### 4. Top Features (by importance)

1. `gh_slot_mean` — per-geohash x time-slot historical demand (by far the most important)
2. `RoadType_Highway`
3. `RoadType_Residential`
4. `gh_mean` — per-geohash historical demand
5. `gh_std`
6. `LargeVehicles_flag`
7. `lanes_x_largeveh`
8. `RoadType_Street`
9. `gh3_slot_mean`
10. `gh4_slot_mean`

**Insight:** The geohash x time-slot interaction (historical demand at a specific place at a specific time) is the single most predictive signal. This confirms the core hypothesis from the reference solution.

---

## File Structure

```
flippy_sol/
├── pipeline.py              # v1 baseline (leakage, retrain on full)
├── pipeline_v2.py           # v2 KFold TE + more features
├── pipeline_v3.py           # v3 day-48-only, simpler
├── pipeline_v4.py           # v4 day-48-only, more features
├── pipeline_v5.py           # v5 day-48-only, broader tuning
├── pipeline_v6.py           # v6 day-48-only, focused tuning
├── pipeline_v7.py           # v7 proven best approach
├── pipeline_v7_final.py     # v7 clean baseline (recommended)
├── pipeline_v8.py           # v8 CatBoost + stacking (overfit)
├── pipeline_v9.py           # v9 dampened stack (overfit)
├── submission.csv           # v1 output
├── submission_v7.csv        # v7 proven output
├── submission_v8.csv        # v8 aggressive output
├── submission_v9.csv        # v9 dampened output
└── README.md                # this file
```

**The `flippy/` directory (read-only) contains:**
- `train.csv`, `test.csv`, `sample_submission.csv`

---

## How to Run

```bash
cd /home/res/Research/230957020/flippy_sol
source .venv/bin/activate

# Run the proven baseline (v7_final)
python pipeline_v7_final.py

# Output: submission_v7_final.csv
```

**Requirements:**
- Python 3.12+
- lightgbm
- pandas
- numpy
- scikit-learn
- pygeohash

Installed via: `uv pip install lightgbm pandas numpy scikit-learn pygeohash`

---

## Key Takeaways

1. **Spatio-temporal interactions matter most.** `geohash x time_slot` historical demand is the dominant feature.
2. **Time-aware validation is critical.** Training on day 48 and validating on day 49 gave the only honest performance estimate.
3. **More features != better.** v4 added more features and scored worse than v3. The 33-feature v7 set was optimal.
4. **Stacking overfit.** Validation R2 of 82+ did not translate to better platform scores. The honest ~69 R2 was the real performance ceiling.
5. **Aggressive subsampling helps.** feature_fraction=0.55 forced generalization on limited data.
