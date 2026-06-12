"""
Traffic Demand Prediction Pipeline
Reads from ../flippy/ (read-only), writes outputs to ./flippy_sol/
"""
import os
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
import pygeohash as pgh

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
FLIPPY = '/home/res/Research/230957020/flippy'
OUTDIR = '/home/res/Research/230957020/flippy_sol'

train_path = os.path.join(FLIPPY, 'train.csv')
test_path  = os.path.join(FLIPPY, 'test.csv')
sample_path = os.path.join(FLIPPY, 'sample_submission.csv')

# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
print("Loading data...")
train = pd.read_csv(train_path)
test  = pd.read_csv(test_path)

train['is_train'] = 1
test['is_train']  = 0

train['data_source'] = 'train'
test['data_source']  = 'test'

# Combine for feature engineering
combined = pd.concat([train, test], ignore_index=True)

# ------------------------------------------------------------------
# 1. Parse timestamp to cyclical features + time slot
# ------------------------------------------------------------------
print("Engineering time features...")

def parse_time(t):
    """Parse 'H:MM' or 'HH:MM' into hour and minute."""
    parts = t.split(':')
    h = int(parts[0])
    m = int(parts[1])
    return h, m

combined[['hour', 'minute']] = combined['timestamp'].apply(lambda t: pd.Series(parse_time(t)))

# Time slot: every 15 min block (0-95)
combined['time_slot'] = combined['hour'] * 4 + combined['minute'] // 15

# Cyclical encoding
combined['sin_hour']   = np.sin(2 * np.pi * combined['hour'] / 24)
combined['cos_hour']   = np.cos(2 * np.pi * combined['hour'] / 24)
combined['sin_minute'] = np.sin(2 * np.pi * combined['minute'] / 60)
combined['cos_minute'] = np.cos(2 * np.pi * combined['minute'] / 60)
combined['sin_slot']   = np.sin(2 * np.pi * combined['time_slot'] / 96)
combined['cos_slot']   = np.cos(2 * np.pi * combined['time_slot'] / 96)

# ------------------------------------------------------------------
# 2. Geohash decoding + prefix features
# ------------------------------------------------------------------
print("Decoding geohash...")

def decode_geohash(g):
    try:
        lat, lon = pgh.decode(g)
        return pd.Series([lat, lon])
    except Exception:
        return pd.Series([np.nan, np.nan])

combined[['lat', 'lon']] = combined['geohash'].apply(decode_geohash)

# Geohash prefixes for hierarchical aggregation
combined['geohash_4'] = combined['geohash'].str[:4]
combined['geohash_3'] = combined['geohash'].str[:3]
combined['geohash_2'] = combined['geohash'].str[:2]

# ------------------------------------------------------------------
# 3. Imputation
# ------------------------------------------------------------------
print("Imputing missing values...")

# Temperature: hierarchical by geohash_4 + day, then geohash_3 + day, then global
combined['Temperature'] = combined.groupby(['geohash_4', 'day'])['Temperature'].transform(
    lambda x: x.fillna(x.median())
)
combined['Temperature'] = combined.groupby(['geohash_3', 'day'])['Temperature'].transform(
    lambda x: x.fillna(x.median())
)
combined['Temperature'] = combined['Temperature'].fillna(combined['Temperature'].median())

# RoadType: mode per geohash, fallback to global mode
road_mode_global = combined['RoadType'].mode()[0] if not combined['RoadType'].mode().empty else 'Residential'
combined['RoadType'] = combined.groupby('geohash')['RoadType'].transform(
    lambda x: x.fillna(x.mode()[0] if not x.mode().empty else road_mode_global)
)
combined['RoadType'] = combined['RoadType'].fillna(road_mode_global)

# Weather: mode per geohash, fallback to global mode
weather_mode_global = combined['Weather'].mode()[0] if not combined['Weather'].mode().empty else 'Sunny'
combined['Weather'] = combined.groupby('geohash')['Weather'].transform(
    lambda x: x.fillna(x.mode()[0] if not x.mode().empty else weather_mode_global)
)
combined['Weather'] = combined['Weather'].fillna(weather_mode_global)

# ------------------------------------------------------------------
# 4. Categorical encodings
# ------------------------------------------------------------------
print("Encoding categoricals...")

combined['LargeVehicles_flag'] = (combined['LargeVehicles'] == 'Allowed').astype(int)
combined['Landmarks_flag']     = (combined['Landmarks'] == 'Yes').astype(int)

# One-hot for RoadType and Weather (small cardinality)
combined = pd.get_dummies(combined, columns=['RoadType', 'Weather'], drop_first=False)

# ------------------------------------------------------------------
# 5. Target encoding (leakage-safe)
# ------------------------------------------------------------------
print("Building target encoding features...")

# Split back to train/test for target encoding
train_df = combined[combined['is_train'] == 1].copy()
test_df  = combined[combined['is_train'] == 0].copy()

# We have days 48 and 49 in train. Day 48 is history; day 49 is the target day.
# Use day 48 ONLY to compute target encodings for day 49 and test.
# This prevents leakage.
hist = train_df[train_df['day'] == 48].copy()

# Global mean from history
GLOBAL_DEMAND_MEAN = hist['demand'].mean()

# geohash × time_slot
te_map = hist.groupby(['geohash', 'time_slot'])['demand'].mean().reset_index()
te_map.rename(columns={'demand': 'te_geohash_slot'}, inplace=True)

# geohash_4 × time_slot
te_map4 = hist.groupby(['geohash_4', 'time_slot'])['demand'].mean().reset_index()
te_map4.rename(columns={'demand': 'te_geohash4_slot'}, inplace=True)

# geohash_3 × time_slot
te_map3 = hist.groupby(['geohash_3', 'time_slot'])['demand'].mean().reset_index()
te_map3.rename(columns={'demand': 'te_geohash3_slot'}, inplace=True)

# geohash alone (for fallback)
te_g = hist.groupby('geohash')['demand'].mean().reset_index()
te_g.rename(columns={'demand': 'te_geohash'}, inplace=True)

# geohash_4 alone
te_g4 = hist.groupby('geohash_4')['demand'].mean().reset_index()
te_g4.rename(columns={'demand': 'te_geohash4'}, inplace=True)

# geohash_3 alone
te_g3 = hist.groupby('geohash_3')['demand'].mean().reset_index()
te_g3.rename(columns={'demand': 'te_geohash3'}, inplace=True)

# Merge into combined
train_df = train_df.merge(te_map, on=['geohash', 'time_slot'], how='left')
train_df = train_df.merge(te_map4, on=['geohash_4', 'time_slot'], how='left')
train_df = train_df.merge(te_map3, on=['geohash_3', 'time_slot'], how='left')
train_df = train_df.merge(te_g, on='geohash', how='left')
train_df = train_df.merge(te_g4, on='geohash_4', how='left')
train_df = train_df.merge(te_g3, on='geohash_3', how='left')

test_df = test_df.merge(te_map, on=['geohash', 'time_slot'], how='left')
test_df = test_df.merge(te_map4, on=['geohash_4', 'time_slot'], how='left')
test_df = test_df.merge(te_map3, on=['geohash_3', 'time_slot'], how='left')
test_df = test_df.merge(te_g, on='geohash', how='left')
test_df = test_df.merge(te_g4, on='geohash_4', how='left')
test_df = test_df.merge(te_g3, on='geohash_3', how='left')

# Fallback chain for target encoding
for df in [train_df, test_df]:
    df['te_geohash_slot'] = df['te_geohash_slot'].fillna(df['te_geohash'])
    df['te_geohash_slot'] = df['te_geohash_slot'].fillna(df['te_geohash4'])
    df['te_geohash_slot'] = df['te_geohash_slot'].fillna(df['te_geohash3'])
    df['te_geohash_slot'] = df['te_geohash_slot'].fillna(GLOBAL_DEMAND_MEAN)

    df['te_geohash4_slot'] = df['te_geohash4_slot'].fillna(df['te_geohash4'])
    df['te_geohash4_slot'] = df['te_geohash4_slot'].fillna(df['te_geohash3'])
    df['te_geohash4_slot'] = df['te_geohash4_slot'].fillna(GLOBAL_DEMAND_MEAN)

    df['te_geohash3_slot'] = df['te_geohash3_slot'].fillna(df['te_geohash3'])
    df['te_geohash3_slot'] = df['te_geohash3_slot'].fillna(GLOBAL_DEMAND_MEAN)

# ------------------------------------------------------------------
# 6. Additional interaction features
# ------------------------------------------------------------------
print("Adding interaction features...")

for df in [train_df, test_df]:
    df['lanes_x_landmarks'] = df['NumberofLanes'] * df['Landmarks_flag']
    df['lanes_x_largeveh']  = df['NumberofLanes'] * df['LargeVehicles_flag']
    df['temp_x_weather']    = df['Temperature']  # weather already one-hot encoded
    df['lat_x_lon']         = df['lat'] * df['lon']
    df['hour_x_lanes']      = df['hour'] * df['NumberofLanes']
    df['slot_x_geohash4']   = df['time_slot'].astype(str) + '_' + df['geohash_4'].astype(str)
    # Also count-encoded slot_x_geohash4 frequency

# Frequency encoding for slot_x_geohash4
freq = pd.concat([train_df[['slot_x_geohash4']], test_df[['slot_x_geohash4']]]).groupby('slot_x_geohash4').size().reset_index(name='slot_geohash4_freq')
train_df = train_df.merge(freq, on='slot_x_geohash4', how='left')
test_df  = test_df.merge(freq, on='slot_x_geohash4', how='left')

# ------------------------------------------------------------------
# 7. Drop non-feature columns
# ------------------------------------------------------------------
print("Preparing model inputs...")

drop_cols = [
    'Index', 'geohash', 'day', 'timestamp', 'demand', 'is_train', 'data_source',
    'LargeVehicles', 'Landmarks', 'geohash_4', 'geohash_3', 'geohash_2',
    'slot_x_geohash4'
]

# Collect remaining feature columns (numeric / bool / already encoded)
feature_cols = [c for c in train_df.columns if c not in drop_cols]

# Ensure no object columns remain
obj_cols = train_df[feature_cols].select_dtypes(include='object').columns.tolist()
if obj_cols:
    print("Warning: dropping remaining object columns:", obj_cols)
    feature_cols = [c for c in feature_cols if c not in obj_cols]

X_train = train_df[feature_cols]
y_train = train_df['demand']
X_test  = test_df[feature_cols]

# ------------------------------------------------------------------
# 8. Time-aware validation: train on day 48, validate on day 49
# ------------------------------------------------------------------
print("Training LightGBM with time-aware validation...")

X_tr = train_df[train_df['day'] == 48][feature_cols]
y_tr = train_df[train_df['day'] == 48]['demand']
X_va = train_df[train_df['day'] == 49][feature_cols]
y_va = train_df[train_df['day'] == 49]['demand']

print(f"  Train size: {len(X_tr)}, Valid size: {len(X_va)}")

lgb_train = lgb.Dataset(X_tr, y_tr)
lgb_valid = lgb.Dataset(X_va, y_va, reference=lgb_train)

params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 63,
    'learning_rate': 0.05,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.9,
    'bagging_freq': 5,
    'verbose': -1,
    'n_jobs': -1,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
}

model = lgb.train(
    params,
    lgb_train,
    num_boost_round=2000,
    valid_sets=[lgb_train, lgb_valid],
    valid_names=['train', 'valid'],
    callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)]
)

# Validation metrics
y_pred_va = model.predict(X_va, num_iteration=model.best_iteration)
val_r2 = r2_score(y_va, y_pred_va)
val_score = max(0, 100 * val_r2)
print(f"\nValidation R2: {val_r2:.6f}")
print(f"Validation Score (max(0,100*R2)): {val_score:.4f}")

# ------------------------------------------------------------------
# 9. Retrain on full train data (day 48 + day 49) for final submission
# ------------------------------------------------------------------
print("\nRetraining on full train data for final submission...")

lgb_full = lgb.Dataset(X_train, y_train)
model_full = lgb.train(
    params,
    lgb_full,
    num_boost_round=model.best_iteration,
    callbacks=[lgb.log_evaluation(0)]
)

# ------------------------------------------------------------------
# 10. Predict on test
# ------------------------------------------------------------------
print("Predicting on test set...")

test_preds = model_full.predict(X_test)

# Clip negative predictions to 0? Demand is positive (min 6e-07), but R2 penalizes underestimation.
# Let's keep them as-is for now, but ensure no negative values.
test_preds = np.clip(test_preds, 0, None)

submission = pd.DataFrame({
    'Index': test_df['Index'],
    'demand': test_preds
})

# Ensure sorting by Index
submission = submission.sort_values('Index').reset_index(drop=True)

sub_path = os.path.join(OUTDIR, 'submission.csv')
submission.to_csv(sub_path, index=False)
print(f"Submission saved to: {sub_path}")
print(f"Submission shape: {submission.shape}")

# Sanity check against sample (sample only has 5 rows, so just check shape/columns)
sample = pd.read_csv(sample_path)
assert submission.shape == (41778, 2), f"Unexpected shape: {submission.shape}"
assert list(submission.columns) == ['Index', 'demand'], f"Unexpected columns: {submission.columns.tolist()}"
assert submission['Index'].equals(test_df['Index']), "Index mismatch with test!"
print("Submission format validated successfully.")

# ------------------------------------------------------------------
# 11. Feature importance
# ------------------------------------------------------------------
print("\nTop 15 feature importances:")
imp = pd.DataFrame({
    'feature': feature_cols,
    'importance': model_full.feature_importance(importance_type='gain')
}).sort_values('importance', ascending=False)
print(imp.head(15).to_string(index=False))
