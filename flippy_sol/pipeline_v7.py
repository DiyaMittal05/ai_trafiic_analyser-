"""
Traffic Demand Prediction Pipeline v7
Very focused tuning around v6 Model 4 (best: 66.90).
Tries lower feature/bagging fractions, different regularization, and different seeds.
Simple average of top 5 models.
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
combined = pd.get_dummies(combined, columns=['RoadType', 'Weather'], drop_first=False)

# ------------------------------------------------------------------
# 5. Historical statistics from day 48 only
# ------------------------------------------------------------------
print("Computing historical statistics from day 48...")

hist = combined[combined['day'] == 48].copy()
GLOBAL_DEMAND_MEAN = hist['demand'].mean()
GLOBAL_DEMAND_STD  = hist['demand'].std()

# Per geohash
gh_stats = hist.groupby('geohash')['demand'].agg(['mean','std']).reset_index()
gh_stats.columns = ['geohash', 'gh_mean','gh_std']
combined = combined.merge(gh_stats, on='geohash', how='left')

# Per geohash x time_slot
gh_slot = hist.groupby(['geohash', 'time_slot'])['demand'].mean().reset_index()
gh_slot.columns = ['geohash', 'time_slot', 'gh_slot_mean']
combined = combined.merge(gh_slot, on=['geohash', 'time_slot'], how='left')

# Per geohash_4 x time_slot
gh4_slot = hist.groupby(['geohash_4', 'time_slot'])['demand'].mean().reset_index()
gh4_slot.columns = ['geohash_4', 'time_slot', 'gh4_slot_mean']
combined = combined.merge(gh4_slot, on=['geohash_4', 'time_slot'], how='left')

# Per geohash_3 x time_slot
gh3_slot = hist.groupby(['geohash_3', 'time_slot'])['demand'].mean().reset_index()
gh3_slot.columns = ['geohash_3', 'time_slot', 'gh3_slot_mean']
combined = combined.merge(gh3_slot, on=['geohash_3', 'time_slot'], how='left')

# Fallbacks
combined['gh_slot_mean'] = combined['gh_slot_mean'].fillna(combined['gh_mean'])
combined['gh_slot_mean'] = combined['gh_slot_mean'].fillna(combined['gh4_slot_mean'])
combined['gh_slot_mean'] = combined['gh_slot_mean'].fillna(combined['gh3_slot_mean'])
combined['gh_slot_mean'] = combined['gh_slot_mean'].fillna(GLOBAL_DEMAND_MEAN)

combined['gh4_slot_mean'] = combined['gh4_slot_mean'].fillna(combined['gh_mean'])
combined['gh4_slot_mean'] = combined['gh4_slot_mean'].fillna(GLOBAL_DEMAND_MEAN)

combined['gh3_slot_mean'] = combined['gh3_slot_mean'].fillna(combined['gh_mean'])
combined['gh3_slot_mean'] = combined['gh3_slot_mean'].fillna(GLOBAL_DEMAND_MEAN)

combined['gh_mean'] = combined['gh_mean'].fillna(GLOBAL_DEMAND_MEAN)
combined['gh_std'] = combined['gh_std'].fillna(GLOBAL_DEMAND_STD)

# ------------------------------------------------------------------
# 6. Interactions
# ------------------------------------------------------------------
print("Adding interaction features...")

combined['lanes_x_landmarks'] = combined['NumberofLanes'] * combined['Landmarks_flag']
combined['lanes_x_largeveh']  = combined['NumberofLanes'] * combined['LargeVehicles_flag']
combined['lat_x_lon']         = combined['lat'] * combined['lon']
combined['hour_x_lanes']      = combined['hour'] * combined['NumberofLanes']
combined['temp_x_hour']       = combined['Temperature'] * combined['hour']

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
# 9. Very focused tuning around v6 Model 4
# ------------------------------------------------------------------
param_sets = [
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.65, 'bagging_fraction': 0.65, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 447},
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.60, 'bagging_fraction': 0.60, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4471},
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.55, 'bagging_fraction': 0.55, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4472},
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.65, 'bagging_fraction': 0.65, 'bagging_freq': 5, 'reg_alpha': 1.5, 'reg_lambda': 1.5, 'min_child_samples': 5, 'seed': 4473},
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.65, 'bagging_fraction': 0.65, 'bagging_freq': 5, 'reg_alpha': 0.5, 'reg_lambda': 0.5, 'min_child_samples': 5, 'seed': 4474},
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.65, 'bagging_fraction': 0.65, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 3, 'seed': 4475},
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.65, 'bagging_fraction': 0.65, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 7, 'seed': 4476},
    {'num_leaves': 220, 'learning_rate': 0.02, 'feature_fraction': 0.65, 'bagging_fraction': 0.65, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4477},
    {'num_leaves': 180, 'learning_rate': 0.02, 'feature_fraction': 0.65, 'bagging_fraction': 0.65, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4478},
    {'num_leaves': 200, 'learning_rate': 0.015, 'feature_fraction': 0.65, 'bagging_fraction': 0.65, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4479},
    {'num_leaves': 200, 'learning_rate': 0.025, 'feature_fraction': 0.65, 'bagging_fraction': 0.65, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4480},
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.65, 'bagging_fraction': 0.65, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4481},
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.65, 'bagging_fraction': 0.65, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4482},
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.65, 'bagging_fraction': 0.65, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4483},
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.65, 'bagging_fraction': 0.65, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4484},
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
# 10. Ensemble top 5 models by simple average
# ------------------------------------------------------------------
print("\nEnsembling top 5 models (simple average)...")

top5_idx = np.argsort(valid_scores)[-5:][::-1]
print(f"Top 5 models: {[i+1 for i in top5_idx]} with scores {[valid_scores[i] for i in top5_idx]}")

final_preds = np.zeros(len(X_test))
for idx in top5_idx:
    preds = models[idx].predict(X_test, num_iteration=models[idx].best_iteration)
    preds = np.clip(preds, 0, None)
    final_preds += preds / 5
    print(f"  Model {idx+1} test mean: {preds.mean():.6f}")

final_preds = np.clip(final_preds, 0, None)

# ------------------------------------------------------------------
# 11. Submission
# ------------------------------------------------------------------
submission = pd.DataFrame({
    'Index': test_df['Index'],
    'demand': final_preds
})

submission = submission.sort_values('Index').reset_index(drop=True)
sub_path = os.path.join(OUTDIR, 'submission_v7.csv')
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
