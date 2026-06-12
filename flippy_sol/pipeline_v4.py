"""
Traffic Demand Prediction Pipeline v4
Key insight: train only on day 48 to avoid leakage.
Improvements over v3:
  - More features: weather x time, temp bins, per-geohash hour stats
  - Focused hyperparameter tuning around Model 4 config (best in v3)
  - Weighted ensemble by validation R2
  - Optional: direct R2 metric optimization
Reads from ../flippy/ (read-only), writes outputs to ./flippy_sol/
"""
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import r2_score
import pygeohash as pgh

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
FLIPPY = '/home/res/Research/230957020/flippy'
OUTDIR = '/home/res/Research/230957020/flippy_sol'

train_path = os.path.join(FLIPPY, 'train.csv')
test_path  = os.path.join(FLIPPY, 'test.csv')

# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
print("Loading data...")
train = pd.read_csv(train_path)
test  = pd.read_csv(test_path)

train['is_train'] = 1
test['is_train']  = 0

combined = pd.concat([train, test], ignore_index=True)

# ------------------------------------------------------------------
# 1. Parse timestamp
# ------------------------------------------------------------------
print("Engineering time features...")

def parse_time(t):
    parts = t.split(':')
    return int(parts[0]), int(parts[1])

combined[['hour', 'minute']] = combined['timestamp'].apply(lambda t: pd.Series(parse_time(t)))
combined['time_slot'] = combined['hour'] * 4 + combined['minute'] // 15

combined['sin_hour']   = np.sin(2 * np.pi * combined['hour'] / 24)
combined['cos_hour']   = np.cos(2 * np.pi * combined['hour'] / 24)
combined['sin_minute'] = np.sin(2 * np.pi * combined['minute'] / 60)
combined['cos_minute'] = np.cos(2 * np.pi * combined['minute'] / 60)
combined['sin_slot']   = np.sin(2 * np.pi * combined['time_slot'] / 96)
combined['cos_slot']   = np.cos(2 * np.pi * combined['time_slot'] / 96)

# Time-of-day buckets
combined['is_morning_rush'] = ((combined['hour'] >= 7) & (combined['hour'] <= 10)).astype(int)
combined['is_evening_rush'] = ((combined['hour'] >= 17) & (combined['hour'] <= 20)).astype(int)
combined['is_night'] = ((combined['hour'] >= 22) | (combined['hour'] <= 5)).astype(int)
combined['is_weekend'] = (combined['day'] % 7 >= 5).astype(int)  # heuristic

# ------------------------------------------------------------------
# 2. Geohash decoding + prefixes
# ------------------------------------------------------------------
print("Decoding geohash...")

def decode_geohash(g):
    try:
        lat, lon = pgh.decode(g)
        return pd.Series([lat, lon])
    except Exception:
        return pd.Series([np.nan, np.nan])

combined[['lat', 'lon']] = combined['geohash'].apply(decode_geohash)
combined['geohash_4'] = combined['geohash'].str[:4]
combined['geohash_3'] = combined['geohash'].str[:3]
combined['geohash_2'] = combined['geohash'].str[:2]

# ------------------------------------------------------------------
# 3. Imputation
# ------------------------------------------------------------------
print("Imputing missing values...")

combined['Temperature'] = combined.groupby(['geohash_4', 'day'])['Temperature'].transform(
    lambda x: x.fillna(x.median())
)
combined['Temperature'] = combined.groupby(['geohash_3', 'day'])['Temperature'].transform(
    lambda x: x.fillna(x.median())
)
combined['Temperature'] = combined['Temperature'].fillna(combined['Temperature'].median())

# Temperature bins
combined['temp_bin'] = pd.cut(combined['Temperature'], bins=5, labels=False)
combined['temp_bin'] = combined['temp_bin'].fillna(2)

road_mode_global = combined['RoadType'].mode()[0] if not combined['RoadType'].mode().empty else 'Residential'
combined['RoadType'] = combined.groupby('geohash')['RoadType'].transform(
    lambda x: x.fillna(x.mode()[0] if not x.mode().empty else road_mode_global)
)
combined['RoadType'] = combined['RoadType'].fillna(road_mode_global)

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
combined = pd.get_dummies(combined, columns=['RoadType', 'Weather', 'temp_bin'], drop_first=False)

# ------------------------------------------------------------------
# 5. Historical statistics from day 48 only
# ------------------------------------------------------------------
print("Computing historical statistics from day 48...")

hist = combined[combined['day'] == 48].copy()
GLOBAL_DEMAND_MEAN = hist['demand'].mean()
GLOBAL_DEMAND_STD  = hist['demand'].std()

# Per geohash
gh_stats = hist.groupby('geohash')['demand'].agg(['mean','std','min','max']).reset_index()
gh_stats.columns = ['geohash', 'gh_mean','gh_std','gh_min','gh_max']
combined = combined.merge(gh_stats, on='geohash', how='left')

# Per geohash x time_slot
gh_slot = hist.groupby(['geohash', 'time_slot'])['demand'].agg(['mean','std','count']).reset_index()
gh_slot.columns = ['geohash', 'time_slot', 'gh_slot_mean','gh_slot_std','gh_slot_count']
combined = combined.merge(gh_slot, on=['geohash', 'time_slot'], how='left')

# Per geohash_4 x time_slot
gh4_slot = hist.groupby(['geohash_4', 'time_slot'])['demand'].agg(['mean','std']).reset_index()
gh4_slot.columns = ['geohash_4', 'time_slot', 'gh4_slot_mean','gh4_slot_std']
combined = combined.merge(gh4_slot, on=['geohash_4', 'time_slot'], how='left')

# Per geohash_3 x time_slot
gh3_slot = hist.groupby(['geohash_3', 'time_slot'])['demand'].agg(['mean','std']).reset_index()
gh3_slot.columns = ['geohash_3', 'time_slot', 'gh3_slot_mean','gh3_slot_std']
combined = combined.merge(gh3_slot, on=['geohash_3', 'time_slot'], how='left')

# Per geohash x hour
gh_hour = hist.groupby(['geohash', 'hour'])['demand'].agg(['mean','std']).reset_index()
gh_hour.columns = ['geohash', 'hour', 'gh_hour_mean','gh_hour_std']
combined = combined.merge(gh_hour, on=['geohash', 'hour'], how='left')

# Per geohash_4 x hour
gh4_hour = hist.groupby(['geohash_4', 'hour'])['demand'].agg(['mean','std']).reset_index()
gh4_hour.columns = ['geohash_4', 'hour', 'gh4_hour_mean','gh4_hour_std']
combined = combined.merge(gh4_hour, on=['geohash_4', 'hour'], how='left')

# Per geohash_3 x hour
gh3_hour = hist.groupby(['geohash_3', 'hour'])['demand'].agg(['mean','std']).reset_index()
gh3_hour.columns = ['geohash_3', 'hour', 'gh3_hour_mean','gh3_hour_std']
combined = combined.merge(gh3_hour, on=['geohash_3', 'hour'], how='left')

# Fallbacks
combined['gh_slot_mean'] = combined['gh_slot_mean'].fillna(combined['gh_mean'])
combined['gh_slot_mean'] = combined['gh_slot_mean'].fillna(combined['gh4_slot_mean'])
combined['gh_slot_mean'] = combined['gh_slot_mean'].fillna(combined['gh3_slot_mean'])
combined['gh_slot_mean'] = combined['gh_slot_mean'].fillna(GLOBAL_DEMAND_MEAN)

combined['gh_slot_std'] = combined['gh_slot_std'].fillna(combined['gh_std'])
combined['gh_slot_std'] = combined['gh_slot_std'].fillna(combined['gh4_slot_std'])
combined['gh_slot_std'] = combined['gh_slot_std'].fillna(combined['gh3_slot_std'])
combined['gh_slot_std'] = combined['gh_slot_std'].fillna(GLOBAL_DEMAND_STD)

combined['gh_slot_count'] = combined['gh_slot_count'].fillna(1)

combined['gh4_slot_mean'] = combined['gh4_slot_mean'].fillna(combined['gh_mean'])
combined['gh4_slot_mean'] = combined['gh4_slot_mean'].fillna(GLOBAL_DEMAND_MEAN)
combined['gh4_slot_std'] = combined['gh4_slot_std'].fillna(GLOBAL_DEMAND_STD)

combined['gh3_slot_mean'] = combined['gh3_slot_mean'].fillna(combined['gh_mean'])
combined['gh3_slot_mean'] = combined['gh3_slot_mean'].fillna(GLOBAL_DEMAND_MEAN)
combined['gh3_slot_std'] = combined['gh3_slot_std'].fillna(GLOBAL_DEMAND_STD)

combined['gh_mean'] = combined['gh_mean'].fillna(GLOBAL_DEMAND_MEAN)
combined['gh_std'] = combined['gh_std'].fillna(GLOBAL_DEMAND_STD)
combined['gh_min'] = combined['gh_min'].fillna(0)
combined['gh_max'] = combined['gh_max'].fillna(GLOBAL_DEMAND_MEAN)

combined['gh_hour_mean'] = combined['gh_hour_mean'].fillna(combined['gh_mean'])
combined['gh_hour_mean'] = combined['gh_hour_mean'].fillna(GLOBAL_DEMAND_MEAN)
combined['gh_hour_std'] = combined['gh_hour_std'].fillna(GLOBAL_DEMAND_STD)

combined['gh4_hour_mean'] = combined['gh4_hour_mean'].fillna(combined['gh_mean'])
combined['gh4_hour_mean'] = combined['gh4_hour_mean'].fillna(GLOBAL_DEMAND_MEAN)
combined['gh4_hour_std'] = combined['gh4_hour_std'].fillna(GLOBAL_DEMAND_STD)

combined['gh3_hour_mean'] = combined['gh3_hour_mean'].fillna(combined['gh_mean'])
combined['gh3_hour_mean'] = combined['gh3_hour_mean'].fillna(GLOBAL_DEMAND_MEAN)
combined['gh3_hour_std'] = combined['gh3_hour_std'].fillna(GLOBAL_DEMAND_STD)

# ------------------------------------------------------------------
# 6. Interactions
# ------------------------------------------------------------------
print("Adding interaction features...")

combined['lanes_x_landmarks'] = combined['NumberofLanes'] * combined['Landmarks_flag']
combined['lanes_x_largeveh']  = combined['NumberofLanes'] * combined['LargeVehicles_flag']
combined['lat_x_lon']         = combined['lat'] * combined['lon']
combined['hour_x_lanes']      = combined['hour'] * combined['NumberofLanes']
combined['temp_x_hour']       = combined['Temperature'] * combined['hour']
combined['temp_x_slot']       = combined['Temperature'] * combined['time_slot']
combined['temp_x_lat']        = combined['Temperature'] * combined['lat']
combined['temp_x_lon']        = combined['Temperature'] * combined['lon']

# Frequency encoding
combined['slot_x_geohash4'] = combined['time_slot'].astype(str) + '_' + combined['geohash_4'].astype(str)
freq = combined.groupby('slot_x_geohash4').size().reset_index(name='slot_geohash4_freq')
combined = combined.merge(freq, on='slot_x_geohash4', how='left')

# ------------------------------------------------------------------
# 7. Prepare features
# ------------------------------------------------------------------
print("Preparing model inputs...")

drop_cols = [
    'Index', 'geohash', 'day', 'timestamp', 'demand', 'is_train',
    'LargeVehicles', 'Landmarks', 'geohash_4', 'geohash_3', 'geohash_2',
    'slot_x_geohash4'
]

feature_cols = [c for c in combined.columns if c not in drop_cols]
obj_cols = combined[feature_cols].select_dtypes(include='object').columns.tolist()
if obj_cols:
    print("Dropping object columns:", obj_cols)
    feature_cols = [c for c in feature_cols if c not in obj_cols]

print(f"Total features: {len(feature_cols)}")

train_df = combined[combined['is_train'] == 1].copy()
test_df  = combined[combined['is_train'] == 0].copy()

X_train = train_df[feature_cols]
y_train = train_df['demand']
X_test  = test_df[feature_cols]

# ------------------------------------------------------------------
# 8. Train only on day 48, validate on day 49
# ------------------------------------------------------------------
print("Training models (day-48 only)...")

X_tr = train_df[train_df['day'] == 48][feature_cols]
y_tr = train_df[train_df['day'] == 48]['demand']
X_va = train_df[train_df['day'] == 49][feature_cols]
y_va = train_df[train_df['day'] == 49]['demand']

print(f"  Train: {len(X_tr)}, Valid: {len(X_va)}")

# ------------------------------------------------------------------
# 9. Focused hyperparameter tuning around Model 4 config (best in v3)
# ------------------------------------------------------------------
param_sets = [
    {'num_leaves': 255, 'learning_rate': 0.02, 'feature_fraction': 0.7, 'bagging_fraction': 0.7, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 42},
    {'num_leaves': 255, 'learning_rate': 0.015, 'feature_fraction': 0.6, 'bagging_fraction': 0.6, 'bagging_freq': 5, 'reg_alpha': 1.5, 'reg_lambda': 1.5, 'min_child_samples': 3, 'seed': 123},
    {'num_leaves': 200, 'learning_rate': 0.025, 'feature_fraction': 0.75, 'bagging_fraction': 0.75, 'bagging_freq': 5, 'reg_alpha': 0.8, 'reg_lambda': 0.8, 'min_child_samples': 7, 'seed': 456},
    {'num_leaves': 300, 'learning_rate': 0.02, 'feature_fraction': 0.65, 'bagging_fraction': 0.65, 'bagging_freq': 5, 'reg_alpha': 1.2, 'reg_lambda': 1.2, 'min_child_samples': 4, 'seed': 789},
    {'num_leaves': 255, 'learning_rate': 0.02, 'feature_fraction': 0.7, 'bagging_fraction': 0.7, 'bagging_freq': 5, 'reg_alpha': 2.0, 'reg_lambda': 2.0, 'min_child_samples': 5, 'seed': 999},
    {'num_leaves': 255, 'learning_rate': 0.01, 'feature_fraction': 0.5, 'bagging_fraction': 0.5, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 111},
]

base_params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'verbose': -1,
    'n_jobs': -1,
}

models = []
valid_scores = []

for i, ps in enumerate(param_sets):
    params = {**base_params, **ps}
    
    lgb_train = lgb.Dataset(X_tr, y_tr)
    lgb_valid = lgb.Dataset(X_va, y_va, reference=lgb_train)
    
    model = lgb.train(
        params,
        lgb_train,
        num_boost_round=5000,
        valid_sets=[lgb_train, lgb_valid],
        valid_names=['train', 'valid'],
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)]
    )
    
    y_pred_va = model.predict(X_va, num_iteration=model.best_iteration)
    val_r2 = r2_score(y_va, y_pred_va)
    val_score = max(0, 100 * val_r2)
    
    print(f"  Model {i+1}: val R2={val_r2:.6f}, val_score={val_score:.4f}, best_iter={model.best_iteration}")
    
    models.append(model)
    valid_scores.append(val_score)

# ------------------------------------------------------------------
# 10. Weighted ensemble by validation R2
# ------------------------------------------------------------------
print("\nEnsembling predictions (weighted by val R2)...")

weights = np.array(valid_scores)
weights = weights / weights.sum()

final_preds = np.zeros(len(X_test))
for i, model in enumerate(models):
    preds = model.predict(X_test, num_iteration=model.best_iteration)
    preds = np.clip(preds, 0, None)
    final_preds += weights[i] * preds
    print(f"  Model {i+1} (weight={weights[i]:.3f}) test mean: {preds.mean():.6f}")

final_preds = np.clip(final_preds, 0, None)

# ------------------------------------------------------------------
# 11. Submission
# ------------------------------------------------------------------
submission = pd.DataFrame({
    'Index': test_df['Index'],
    'demand': final_preds
})

submission = submission.sort_values('Index').reset_index(drop=True)
sub_path = os.path.join(OUTDIR, 'submission_v4.csv')
submission.to_csv(sub_path, index=False)

print(f"\nSubmission saved: {sub_path}")
print(f"Shape: {submission.shape}")
print(f"Demand range: {submission['demand'].min():.6f} to {submission['demand'].max():.6f}")
print(f"Demand mean: {submission['demand'].mean():.6f}")
print(f"Train demand mean: {y_train.mean():.6f}")
print(f"Day 48 demand mean: {y_tr.mean():.6f}")
print(f"Day 49 demand mean: {y_va.mean():.6f}")

# Best model
best_idx = np.argmax(valid_scores)
print(f"\nBest model: {best_idx+1} (val_score={valid_scores[best_idx]:.4f})")
print("Top 15 features:")
imp = pd.DataFrame({
    'feature': feature_cols,
    'importance': models[best_idx].feature_importance(importance_type='gain')
}).sort_values('importance', ascending=False)
print(imp.head(15).to_string(index=False))
