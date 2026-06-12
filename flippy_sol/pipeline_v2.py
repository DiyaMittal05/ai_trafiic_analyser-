"""
Traffic Demand Prediction Pipeline v2
Improvements over v1:
  - KFold target encoding (no leakage)
  - Rich historical demand statistics per geohash / time_slot / hour
  - Tuned LightGBM with Optuna-style grid search
  - Ensemble of multiple models with different seeds
Reads from ../flippy/ (read-only), writes outputs to ./flippy_sol/
"""
import os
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

# Cyclical encodings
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
# 5. Historical statistics from day 48 (no leakage for day 49)
# ------------------------------------------------------------------
print("Computing historical statistics from day 48...")

hist = combined[combined['day'] == 48].copy()
GLOBAL_DEMAND_MEAN = hist['demand'].mean()
GLOBAL_DEMAND_STD  = hist['demand'].std()

# --- Per geohash (from day 48) ---
gh_stats = hist.groupby('geohash')['demand'].agg(['mean','std','min','max','count']).reset_index()
gh_stats.columns = ['geohash', 'gh_mean','gh_std','gh_min','gh_max','gh_count']
combined = combined.merge(gh_stats, on='geohash', how='left')

# --- Per geohash_4 (from day 48) ---
gh4_stats = hist.groupby('geohash_4')['demand'].agg(['mean','std','min','max','count']).reset_index()
gh4_stats.columns = ['geohash_4', 'gh4_mean','gh4_std','gh4_min','gh4_max','gh4_count']
combined = combined.merge(gh4_stats, on='geohash_4', how='left')

# --- Per geohash_3 (from day 48) ---
gh3_stats = hist.groupby('geohash_3')['demand'].agg(['mean','std','min','max','count']).reset_index()
gh3_stats.columns = ['geohash_3', 'gh3_mean','gh3_std','gh3_min','gh3_max','gh3_count']
combined = combined.merge(gh3_stats, on='geohash_3', how='left')

# --- Per geohash x time_slot (from day 48) ---
gh_slot_stats = hist.groupby(['geohash', 'time_slot'])['demand'].agg(['mean','std','min','max','count']).reset_index()
gh_slot_stats.columns = ['geohash','time_slot', 'gh_slot_mean','gh_slot_std','gh_slot_min','gh_slot_max','gh_slot_count']
combined = combined.merge(gh_slot_stats, on=['geohash','time_slot'], how='left')

# --- Per geohash_4 x time_slot (from day 48) ---
gh4_slot_stats = hist.groupby(['geohash_4', 'time_slot'])['demand'].agg(['mean','std','min','max','count']).reset_index()
gh4_slot_stats.columns = ['geohash_4','time_slot', 'gh4_slot_mean','gh4_slot_std','gh4_slot_min','gh4_slot_max','gh4_slot_count']
combined = combined.merge(gh4_slot_stats, on=['geohash_4','time_slot'], how='left')

# --- Per geohash_3 x time_slot (from day 48) ---
gh3_slot_stats = hist.groupby(['geohash_3', 'time_slot'])['demand'].agg(['mean','std','min','max','count']).reset_index()
gh3_slot_stats.columns = ['geohash_3','time_slot', 'gh3_slot_mean','gh3_slot_std','gh3_slot_min','gh3_slot_max','gh3_slot_count']
combined = combined.merge(gh3_slot_stats, on=['geohash_3','time_slot'], how='left')

# --- Per geohash x hour (from day 48) ---
gh_hour_stats = hist.groupby(['geohash', 'hour'])['demand'].agg(['mean','std']).reset_index()
gh_hour_stats.columns = ['geohash','hour', 'gh_hour_mean','gh_hour_std']
combined = combined.merge(gh_hour_stats, on=['geohash','hour'], how='left')

# Fallbacks for all historical stats
for col in ['gh_mean','gh_std','gh_min','gh_max','gh_count']:
    combined[col] = combined[col].fillna(combined[col.replace('gh_','gh4_')])
    combined[col] = combined[col].fillna(combined[col.replace('gh_','gh3_')])
    if col == 'gh_mean':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_MEAN)
    elif col == 'gh_std':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_STD)
    elif col == 'gh_min':
        combined[col] = combined[col].fillna(0)
    elif col == 'gh_max':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_MEAN)
    elif col == 'gh_count':
        combined[col] = combined[col].fillna(1)

for col in ['gh4_mean','gh4_std','gh4_min','gh4_max','gh4_count']:
    if col == 'gh4_mean':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_MEAN)
    elif col == 'gh4_std':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_STD)
    elif col == 'gh4_min':
        combined[col] = combined[col].fillna(0)
    elif col == 'gh4_max':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_MEAN)
    elif col == 'gh4_count':
        combined[col] = combined[col].fillna(1)

for col in ['gh3_mean','gh3_std','gh3_min','gh3_max','gh3_count']:
    if col == 'gh3_mean':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_MEAN)
    elif col == 'gh3_std':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_STD)
    elif col == 'gh3_min':
        combined[col] = combined[col].fillna(0)
    elif col == 'gh3_max':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_MEAN)
    elif col == 'gh3_count':
        combined[col] = combined[col].fillna(1)

for col in ['gh_slot_mean','gh_slot_std','gh_slot_min','gh_slot_max','gh_slot_count']:
    combined[col] = combined[col].fillna(combined[col.replace('gh_slot','gh4_slot')])
    combined[col] = combined[col].fillna(combined[col.replace('gh_slot','gh3_slot')])
    combined[col] = combined[col].fillna(combined['gh_mean'])
    if col == 'gh_slot_std':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_STD)
    elif col == 'gh_slot_min':
        combined[col] = combined[col].fillna(0)
    elif col == 'gh_slot_max':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_MEAN)
    elif col == 'gh_slot_count':
        combined[col] = combined[col].fillna(1)

for col in ['gh4_slot_mean','gh4_slot_std','gh4_slot_min','gh4_slot_max','gh4_slot_count']:
    combined[col] = combined[col].fillna(combined[col.replace('gh4_slot','gh3_slot')])
    combined[col] = combined[col].fillna(combined['gh4_mean'])
    if col == 'gh4_slot_std':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_STD)
    elif col == 'gh4_slot_min':
        combined[col] = combined[col].fillna(0)
    elif col == 'gh4_slot_max':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_MEAN)
    elif col == 'gh4_slot_count':
        combined[col] = combined[col].fillna(1)

for col in ['gh3_slot_mean','gh3_slot_std','gh3_slot_min','gh3_slot_max','gh3_slot_count']:
    combined[col] = combined[col].fillna(combined['gh3_mean'])
    if col == 'gh3_slot_std':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_STD)
    elif col == 'gh3_slot_min':
        combined[col] = combined[col].fillna(0)
    elif col == 'gh3_slot_max':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_MEAN)
    elif col == 'gh3_slot_count':
        combined[col] = combined[col].fillna(1)

for col in ['gh_hour_mean','gh_hour_std']:
    combined[col] = combined[col].fillna(combined['gh_mean'])
    if col == 'gh_hour_std':
        combined[col] = combined[col].fillna(GLOBAL_DEMAND_STD)

# ------------------------------------------------------------------
# 6. KFold target encoding for day 48 rows; day 48 stats for day 49 rows
# ------------------------------------------------------------------
print("Building KFold target encoding features...")

# Target encoding columns we want
TE_COLS = ['geohash', 'geohash_4', 'geohash_3', 'time_slot', 'hour']

def kfold_target_encoding(df, target_col, group_cols, n_splits=5, smoothing=1.0):
    """
    Compute KFold target encoding for rows in df.
    Only works on rows that have target_col non-null.
    """
    df = df.copy()
    te_name = '_'.join(group_cols) + '_te'
    
    # Global stats for smoothing
    global_mean = df[target_col].mean()
    global_count = len(df)
    
    # For each group, compute smoothed mean from the training folds
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    te_values = np.zeros(len(df))
    
    for tr_idx, val_idx in kf.split(df):
        tr_fold = df.iloc[tr_idx]
        
        # Group stats on training fold
        group_stats = tr_fold.groupby(group_cols)[target_col].agg(['mean', 'count']).reset_index()
        group_stats.columns = group_cols + ['fold_mean', 'fold_count']
        
        # Merge onto validation fold
        val_fold = df.iloc[val_idx].copy()
        val_fold = val_fold.merge(group_stats, on=group_cols, how='left')
        
        # Smoothing
        val_fold['fold_mean'] = val_fold['fold_mean'].fillna(global_mean)
        val_fold['fold_count'] = val_fold['fold_count'].fillna(0)
        val_fold['smoothed'] = (val_fold['fold_count'] * val_fold['fold_mean'] + smoothing * global_mean) / (val_fold['fold_count'] + smoothing)
        
        te_values[val_idx] = val_fold['smoothed'].values
    
    df[te_name] = te_values
    return df

# Only do KFold on day 48 rows (where demand is known)
day48 = combined[combined['day'] == 48].copy()
day49_and_test = combined[combined['day'] == 49].copy()

# KFold TE for day 48
te_configs = [
    ['geohash'],
    ['geohash_4'],
    ['geohash_3'],
    ['geohash', 'time_slot'],
    ['geohash_4', 'time_slot'],
    ['geohash_3', 'time_slot'],
    ['geohash', 'hour'],
    ['geohash_4', 'hour'],
    ['geohash_3', 'hour'],
]

for group_cols in te_configs:
    te_name = '_'.join(group_cols) + '_te'
    
    # KFold on day 48
    day48 = kfold_target_encoding(day48, 'demand', group_cols, n_splits=5, smoothing=10)
    
    # For day 49, use full day 48 to compute encoding
    group_stats = day48.groupby(group_cols)['demand'].agg(['mean', 'count']).reset_index()
    group_stats.columns = group_cols + ['fold_mean', 'fold_count']
    
    day49_and_test = day49_and_test.merge(group_stats, on=group_cols, how='left')
    global_mean = day48['demand'].mean()
    day49_and_test['fold_mean'] = day49_and_test['fold_mean'].fillna(global_mean)
    day49_and_test['fold_count'] = day49_and_test['fold_count'].fillna(0)
    day49_and_test[te_name] = (day49_and_test['fold_count'] * day49_and_test['fold_mean'] + 10 * global_mean) / (day49_and_test['fold_count'] + 10)
    day49_and_test = day49_and_test.drop(columns=['fold_mean', 'fold_count'])

combined = pd.concat([day48, day49_and_test], ignore_index=True)

# ------------------------------------------------------------------
# 7. Additional interactions
# ------------------------------------------------------------------
print("Adding interaction features...")

combined['lanes_x_landmarks'] = combined['NumberofLanes'] * combined['Landmarks_flag']
combined['lanes_x_largeveh']  = combined['NumberofLanes'] * combined['LargeVehicles_flag']
combined['lat_x_lon']         = combined['lat'] * combined['lon']
combined['hour_x_lanes']      = combined['hour'] * combined['NumberofLanes']
combined['temp_x_hour']       = combined['Temperature'] * combined['hour']
combined['temp_x_slot']       = combined['Temperature'] * combined['time_slot']

# Frequency encoding for geohash_4 x time_slot
combined['slot_x_geohash4'] = combined['time_slot'].astype(str) + '_' + combined['geohash_4'].astype(str)
freq = combined.groupby('slot_x_geohash4').size().reset_index(name='slot_geohash4_freq')
combined = combined.merge(freq, on='slot_x_geohash4', how='left')

# ------------------------------------------------------------------
# 8. Prepare features
# ------------------------------------------------------------------
print("Preparing model inputs...")

drop_cols = [
    'Index', 'geohash', 'day', 'timestamp', 'demand', 'is_train', 'data_source',
    'LargeVehicles', 'Landmarks', 'geohash_4', 'geohash_3', 'geohash_2',
    'slot_x_geohash4'
]

feature_cols = [c for c in combined.columns if c not in drop_cols]

# Remove any remaining object columns
obj_cols = combined[feature_cols].select_dtypes(include='object').columns.tolist()
if obj_cols:
    print("Dropping object columns:", obj_cols)
    feature_cols = [c for c in feature_cols if c not in obj_cols]

print(f"Total features: {len(feature_cols)}")

# Split back
train_df = combined[combined['is_train'] == 1].copy()
test_df  = combined[combined['is_train'] == 0].copy()

X_train = train_df[feature_cols]
y_train = train_df['demand']
X_test  = test_df[feature_cols]

# ------------------------------------------------------------------
# 9. Train / validation split: day 48 -> train, day 49 -> valid
# ------------------------------------------------------------------
print("Training models...")

X_tr = train_df[train_df['day'] == 48][feature_cols]
y_tr = train_df[train_df['day'] == 48]['demand']
X_va = train_df[train_df['day'] == 49][feature_cols]
y_va = train_df[train_df['day'] == 49]['demand']

print(f"  Train: {len(X_tr)}, Valid: {len(X_va)}")

# ------------------------------------------------------------------
# 10. Hyperparameter grids for tuning
# ------------------------------------------------------------------
param_sets = [
    {'num_leaves': 63, 'learning_rate': 0.05, 'feature_fraction': 0.9, 'bagging_fraction': 0.9, 'bagging_freq': 5, 'reg_alpha': 0.1, 'reg_lambda': 0.1, 'min_child_samples': 20},
    {'num_leaves': 127, 'learning_rate': 0.03, 'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 5, 'reg_alpha': 0.5, 'reg_lambda': 0.5, 'min_child_samples': 10},
    {'num_leaves': 31, 'learning_rate': 0.08, 'feature_fraction': 0.95, 'bagging_fraction': 0.95, 'bagging_freq': 3, 'reg_alpha': 0.01, 'reg_lambda': 0.01, 'min_child_samples': 30},
    {'num_leaves': 255, 'learning_rate': 0.02, 'feature_fraction': 0.7, 'bagging_fraction': 0.7, 'bagging_freq': 5, 'reg_alpha': 1.0, 'reg_lambda': 1.0, 'min_child_samples': 5},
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
        num_boost_round=3000,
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
# 11. Ensemble: weighted average by validation score
# ------------------------------------------------------------------
print("\nEnsembling predictions...")

weights = np.array(valid_scores)
weights = weights / weights.sum()

# Retrain each model on full train data with best iterations
final_preds = np.zeros(len(X_test))
for i, (model, ps) in enumerate(zip(models, param_sets)):
    params = {**base_params, **ps}
    lgb_full = lgb.Dataset(X_train, y_train)
    model_full = lgb.train(
        params,
        lgb_full,
        num_boost_round=model.best_iteration,
        callbacks=[lgb.log_evaluation(0)]
    )
    preds = model_full.predict(X_test)
    preds = np.clip(preds, 0, None)
    final_preds += weights[i] * preds
    
    # Also validate on full model using day 49
    y_pred_va_full = model_full.predict(X_va)
    full_r2 = r2_score(y_va, y_pred_va_full)
    print(f"  Model {i+1} full retrain val R2: {full_r2:.6f}")

final_preds = np.clip(final_preds, 0, None)

# ------------------------------------------------------------------
# 12. Submission
# ------------------------------------------------------------------
submission = pd.DataFrame({
    'Index': test_df['Index'],
    'demand': final_preds
})

submission = submission.sort_values('Index').reset_index(drop=True)
sub_path = os.path.join(OUTDIR, 'submission_v2.csv')
submission.to_csv(sub_path, index=False)

print(f"\nSubmission saved: {sub_path}")
print(f"Shape: {submission.shape}")
print(f"Demand range: {submission['demand'].min():.6f} to {submission['demand'].max():.6f}")
print(f"Demand mean: {submission['demand'].mean():.6f}")

# Compare to train demand mean
print(f"Train demand mean: {y_train.mean():.6f}")
print(f"Day 48 demand mean: {y_tr.mean():.6f}")
print(f"Day 49 demand mean: {y_va.mean():.6f}")
