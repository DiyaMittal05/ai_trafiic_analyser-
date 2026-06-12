"""
Traffic Demand Prediction Pipeline v9
Option B: Dampened stack.
Same v8 feature engineering + base models, but more conservative prediction.
Strategy:
  1. Ridge meta-learner with stronger regularization (alpha=10)
  2. Blend: 70% dampened stack + 30% raw LightGBM average
  3. Cap predictions at 1.0
Reads from ../flippy/ (read-only), writes outputs to ./flippy_sol/
"""
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.cluster import KMeans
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

combined['Weather_orig'] = combined['Weather']
combined['RoadType_orig'] = combined['RoadType']

combined = pd.get_dummies(combined, columns=['RoadType', 'Weather'], drop_first=False)

# ------------------------------------------------------------------
# 5. Interaction features
# ------------------------------------------------------------------
print("Adding interaction features...")

for w in combined['Weather_orig'].unique():
    col = f'Weather_{w}_x_slot'
    combined[col] = combined[f'Weather_{w}'] * combined['time_slot']

for r in combined['RoadType_orig'].unique():
    col = f'RoadType_{r}_x_slot'
    combined[col] = combined[f'RoadType_{r}'] * combined['time_slot']

# ------------------------------------------------------------------
# 6. Spatial clustering
# ------------------------------------------------------------------
print("Adding spatial clustering...")

hist_coords = combined[combined['day'] == 48][['lat', 'lon']].dropna()
kmeans = KMeans(n_clusters=8, random_state=42, n_init=10).fit(hist_coords)
combined['cluster'] = kmeans.predict(combined[['lat', 'lon']].fillna(hist_coords.mean()))

cluster_stats = combined[combined['day'] == 48].groupby('cluster')['demand'].agg(['mean','std']).reset_index()
cluster_stats.columns = ['cluster', 'cluster_mean', 'cluster_std']
combined = combined.merge(cluster_stats, on='cluster', how='left')
combined['cluster_mean'] = combined['cluster_mean'].fillna(combined['cluster_mean'].median())
combined['cluster_std'] = combined['cluster_std'].fillna(combined['cluster_std'].median())

# ------------------------------------------------------------------
# 7. Unseen geohash flag
# ------------------------------------------------------------------
print("Flagging unseen geohashes...")

geohashes_48 = set(combined[combined['day'] == 48]['geohash'])
combined['is_unseen_geohash'] = (~combined['geohash'].isin(geohashes_48)).astype(int)

# ------------------------------------------------------------------
# 8. Historical statistics from day 48 only
# ------------------------------------------------------------------
print("Computing historical statistics from day 48...")

hist = combined[combined['day'] == 48].copy()
GLOBAL_DEMAND_MEAN = hist['demand'].mean()
GLOBAL_DEMAND_STD  = hist['demand'].std()

gh_stats = hist.groupby('geohash')['demand'].agg(['mean','std']).reset_index()
gh_stats.columns = ['geohash', 'gh_mean','gh_std']
combined = combined.merge(gh_stats, on='geohash', how='left')

gh_slot = hist.groupby(['geohash', 'time_slot'])['demand'].mean().reset_index()
gh_slot.columns = ['geohash', 'time_slot', 'gh_slot_mean']
combined = combined.merge(gh_slot, on=['geohash', 'time_slot'], how='left')

gh4_slot = hist.groupby(['geohash_4', 'time_slot'])['demand'].mean().reset_index()
gh4_slot.columns = ['geohash_4', 'time_slot', 'gh4_slot_mean']
combined = combined.merge(gh4_slot, on=['geohash_4', 'time_slot'], how='left')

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
# 9. Interactions
# ------------------------------------------------------------------
combined['lanes_x_landmarks'] = combined['NumberofLanes'] * combined['Landmarks_flag']
combined['lanes_x_largeveh']  = combined['NumberofLanes'] * combined['LargeVehicles_flag']
combined['lat_x_lon']         = combined['lat'] * combined['lon']
combined['hour_x_lanes']      = combined['hour'] * combined['NumberofLanes']
combined['temp_x_hour']       = combined['Temperature'] * combined['hour']
combined['temp_x_cluster']    = combined['Temperature'] * combined['cluster']

combined['slot_x_geohash4'] = combined['time_slot'].astype(str) + '_' + combined['geohash_4'].astype(str)
freq = combined.groupby('slot_x_geohash4').size().reset_index(name='slot_geohash4_freq')
combined = combined.merge(freq, on='slot_x_geohash4', how='left')

# ------------------------------------------------------------------
# 10. Prepare features
# ------------------------------------------------------------------
print("Preparing model inputs...")

drop_cols = [
    'Index', 'geohash', 'day', 'timestamp', 'demand', 'is_train',
    'LargeVehicles', 'Landmarks', 'geohash_4', 'geohash_3', 'geohash_2',
    'slot_x_geohash4', 'Weather_orig', 'RoadType_orig', 'cluster'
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
# 11. Train only on day 48, validate on day 49
# ------------------------------------------------------------------
print("Training models (day-48 only)...")

X_tr = train_df[train_df['day'] == 48][feature_cols]
y_tr = train_df[train_df['day'] == 48]['demand']
X_va = train_df[train_df['day'] == 49][feature_cols]
y_va = train_df[train_df['day'] == 49]['demand']

print(f"  Train: {len(X_tr)}, Valid: {len(X_va)}")

# ------------------------------------------------------------------
# 12. LightGBM models
# ------------------------------------------------------------------
lgb_params = [
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.55, 'bagging_fraction': 0.55, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4472},
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.55, 'bagging_fraction': 0.55, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4478},
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.55, 'bagging_fraction': 0.55, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4481},
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.55, 'bagging_fraction': 0.55, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4482},
    {'num_leaves': 200, 'learning_rate': 0.02, 'feature_fraction': 0.55, 'bagging_fraction': 0.55, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5, 'seed': 4483},
]

base_params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'verbose': -1,
    'n_jobs': -1,
}

lgb_models = []
lgb_scores = []

for i, ps in enumerate(lgb_params):
    params = {**base_params, **ps}
    lgb_train = lgb.Dataset(X_tr, y_tr)
    lgb_valid = lgb.Dataset(X_va, y_va, reference=lgb_train)
    
    model = lgb.train(
        params, lgb_train, num_boost_round=5000,
        valid_sets=[lgb_train, lgb_valid],
        valid_names=['train', 'valid'],
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)]
    )
    
    y_pred_va = model.predict(X_va, num_iteration=model.best_iteration)
    val_r2 = r2_score(y_va, y_pred_va)
    val_score = max(0, 100 * val_r2)
    
    print(f"  LightGBM {i+1}: val R2={val_r2:.6f}, val_score={val_score:.4f}, best_iter={model.best_iteration}")
    
    lgb_models.append(model)
    lgb_scores.append(val_score)

# ------------------------------------------------------------------
# 13. CatBoost models
# ------------------------------------------------------------------
print("\nTraining CatBoost models...")

cb_params = [
    {'iterations': 1000, 'learning_rate': 0.05, 'depth': 8, 'l2_leaf_reg': 3, 'random_seed': 42, 'verbose': False},
    {'iterations': 1000, 'learning_rate': 0.03, 'depth': 10, 'l2_leaf_reg': 5, 'random_seed': 123, 'verbose': False},
    {'iterations': 1000, 'learning_rate': 0.08, 'depth': 6, 'l2_leaf_reg': 1, 'random_seed': 456, 'verbose': False},
]

cb_models = []
cb_scores = []

for i, ps in enumerate(cb_params):
    model = CatBoostRegressor(**ps, loss_function='RMSE', thread_count=-1)
    model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=100, verbose=False)
    
    y_pred_va = model.predict(X_va)
    val_r2 = r2_score(y_va, y_pred_va)
    val_score = max(0, 100 * val_r2)
    
    print(f"  CatBoost {i+1}: val R2={val_r2:.6f}, val_score={val_score:.4f}, best_iter={model.get_best_iteration()}")
    
    cb_models.append(model)
    cb_scores.append(val_score)

# ------------------------------------------------------------------
# 14. Stacking: DAMPENED approach
# ------------------------------------------------------------------
print("\nDampened stacking...")

# Day-49 predictions from all models
stack_preds = np.zeros((len(X_va), len(lgb_models) + len(cb_models)))

for i, model in enumerate(lgb_models):
    stack_preds[:, i] = model.predict(X_va, num_iteration=model.best_iteration)

for i, model in enumerate(cb_models):
    stack_preds[:, i + len(lgb_models)] = model.predict(X_va)

# Stronger Ridge regularization (alpha=10 instead of 1) — shrinks coefficients
ridge_strong = Ridge(alpha=10.0)
ridge_strong.fit(stack_preds, y_va)

# Also compute raw LightGBM average
raw_lgb_va = np.zeros(len(X_va))
for model in lgb_models:
    raw_lgb_va += model.predict(X_va, num_iteration=model.best_iteration) / len(lgb_models)

# Blend: 70% dampened stack + 30% raw LightGBM average
y_dampened_va = 0.70 * ridge_strong.predict(stack_preds) + 0.30 * raw_lgb_va

damp_r2 = r2_score(y_va, y_dampened_va)
damp_score = max(0, 100 * damp_r2)
print(f"  Dampened stack val R2={damp_r2:.6f}, val_score={damp_score:.4f}")
print(f"  Ridge(alpha=10) coefficients: {ridge_strong.coef_}")
print(f"  Ridge(alpha=10) intercept: {ridge_strong.intercept_:.6f}")

# ------------------------------------------------------------------
# 15. Final test predictions
# ------------------------------------------------------------------
print("\nPredicting on test set...")

test_preds = np.zeros((len(X_test), len(lgb_models) + len(cb_models)))

for i, model in enumerate(lgb_models):
    test_preds[:, i] = model.predict(X_test, num_iteration=model.best_iteration)

for i, model in enumerate(cb_models):
    test_preds[:, i + len(lgb_models)] = model.predict(X_test)

# Dampened stack
ridge_test = ridge_strong.predict(test_preds)

# Raw LightGBM average
raw_lgb_test = np.zeros(len(X_test))
for model in lgb_models:
    raw_lgb_test += model.predict(X_test, num_iteration=model.best_iteration) / len(lgb_models)

# Blend
final_preds = 0.70 * ridge_test + 0.30 * raw_lgb_test
final_preds = np.clip(final_preds, 0, 1.0)

# ------------------------------------------------------------------
# 16. Submission
# ------------------------------------------------------------------
submission = pd.DataFrame({
    'Index': test_df['Index'],
    'demand': final_preds
})

submission = submission.sort_values('Index').reset_index(drop=True)
sub_path = os.path.join(OUTDIR, 'submission_v9.csv')
submission.to_csv(sub_path, index=False)

print(f"\nSubmission saved: {sub_path}")
print(f"Shape: {submission.shape}")
print(f"Demand range: {submission['demand'].min():.6f} to {submission['demand'].max():.6f}")
print(f"Demand mean: {submission['demand'].mean():.6f}")
print(f"Train demand mean: {y_train.mean():.6f}")
print(f"Day 48 demand mean: {y_tr.mean():.6f}")
print(f"Day 49 demand mean: {y_va.mean():.6f}")

# Best individual model
all_scores = lgb_scores + cb_scores
best_idx = np.argmax(all_scores)
print(f"\nBest individual model: {best_idx+1} (val_score={all_scores[best_idx]:.4f})")
