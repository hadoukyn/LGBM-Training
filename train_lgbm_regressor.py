"""
train_regression_fixed.py

Production-grade LightGBM regression training for trade quality evaluation.
FIXED VERSION - Addresses prediction bias, adds embargo period, improves validation.

Key improvements:
- Asymmetric target transform (reduces bias)
- Embargo period in walk-forward (prevents leakage)
- Per-fold expectancy tracking (early warning)
- Single model deployment (simplified)
- Saved imputation config (production consistency)

Author: Systematic Trading Research
Date: 2026-01-10 (Fixed)
"""

import os
import json
import warnings
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
from dateutil.relativedelta import relativedelta
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================

# Instrument and direction
INSTRUMENT = "US100"
DIRECTION = "Long"

# Paths
BASE_DIR = "C:\\Users\\Administrator\\Desktop\\trading_system"
DATA_FILE = f"{BASE_DIR}\\training\\{INSTRUMENT}_Training_Dataset_{DIRECTION}.xlsx"
OUTPUT_DIR = f"{BASE_DIR}\\training\\outputs\\Regression_Production_Fixed\\{INSTRUMENT.lower()}_{DIRECTION.lower()}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Training period
TRAIN_START = "2021-01-01"
TRAIN_END = "2024-12-31"

# Target columns
REALIZED_R_COL = "Exit_R"
OUTCOME_COL = "Outcome"

# Columns to exclude from features
EXCLUDE_COLS = [
    "Timestamp", "Outcome", "Exit_R", "Stop_Loss_Pips",
    "Entry_Price", "Exit_Price", "Exit_Reason",
    "PnL", "PnL_Pips", "Return_Pct",
]

# Time-series cross-validation
INITIAL_TRAIN_MONTHS = 12
VAL_MONTHS = 1
WALK_FORWARD_STEP = 1
EMBARGO_DAYS = 5  # NEW: Gap between train and validation

# Model configuration (SIMPLIFIED - single model instead of bagging)
USE_SINGLE_MODEL = True  # Set to False to revert to bagging
NUM_BAGS = 1 if USE_SINGLE_MODEL else 5
BAGGING_FRACTION = 0.80
FEATURE_FRACTION = 0.85
SEED_START = 42

# Early stopping
EARLY_STOPPING_ROUNDS = 50
MAX_BOOST_ROUNDS = 2000

# Random seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# LightGBM parameters (adjusted for single model)
BASE_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.02,  # Reduced from 0.03 for better generalization
    "min_child_samples": 250,  # Increased from 100 for more regularization
    "min_child_weight": 0.001,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "max_depth": -1,
    "verbosity": -1,
}

# =============================================================================
# TARGET ENGINEERING (FIXED - ASYMMETRIC TRANSFORM)
# =============================================================================

def transform_r_to_target(r: np.ndarray) -> np.ndarray:
    """
    Asymmetric transform optimized for [-1, +3]R distribution with heavy left mass.
    
    FIXED: Addresses prediction bias from symmetric tanh transform.
    
    Strategy:
    - Linear for small |R| (preserve structure near 0)
    - Logarithmic compression for large positive R (reduce right-tail dominance)
    - Mild expansion for losses (balance gradient signal)
    
    Transform regions:
    - R <= 0 (losses):     t = R / 1.2         → [-0.83, 0]
    - 0 < R <= 1:          t = R               → [0, 1]
    - R > 1 (big wins):    t = 1 + 0.7*ln(R)   → [1, 1.77]
    
    Args:
        r: Realized R-multiples
    
    Returns:
        Transformed targets, range ≈ [-0.83, +1.77]
    """
    r = np.asarray(r, dtype=float)
    t = np.zeros_like(r)
    
    # Region 1: Losses (R <= 0) - slight expansion
    neg_mask = (r <= 0)
    t[neg_mask] = r[neg_mask] / 1.2
    
    # Region 2: Small wins (0 < R <= 1) - linear
    small_pos = (r > 0) & (r <= 1)
    t[small_pos] = r[small_pos]
    
    # Region 3: Large wins (R > 1) - log compression
    large_pos = (r > 1)
    t[large_pos] = 1.0 + 0.7 * np.log1p(r[large_pos] - 1.0)
    
    # Safety clip
    return np.clip(t, -1.0, 2.5)


def inverse_transform(target: np.ndarray) -> np.ndarray:
    """
    Inverse of asymmetric transform.
    
    Args:
        target: Transformed predictions
    
    Returns:
        Predicted R-multiples
    """
    target = np.asarray(target, dtype=float)
    r = np.zeros_like(target)
    
    # Region 1: target <= 0
    neg_mask = (target <= 0)
    r[neg_mask] = target[neg_mask] * 1.2
    
    # Region 2: 0 < target <= 1
    small_pos = (target > 0) & (target <= 1)
    r[small_pos] = target[small_pos]
    
    # Region 3: target > 1
    large_pos = (target > 1)
    r[large_pos] = 1.0 + np.expm1((target[large_pos] - 1.0) / 0.7)
    
    return r


def build_sample_weights(r: np.ndarray) -> np.ndarray:
    """
    Magnitude-based weighting for regression.
    
    Principles:
    1. Large |R| outcomes are stronger signals
    2. Full losses (-1R) are critical to avoid
    3. Near-zero outcomes (|R| < 0.2) are noisy—downweight
    4. Tail winners (+2R to +3R) drive expectancy—upweight
    
    Weight formula:
    - Base: 1.0
    - Magnitude boost: +0.6 * min(|R|, 2.5)
    - Noise penalty: ×0.7 if |R| < 0.2
    - Full loss emphasis: ×1.3 if R = -1.0
    
    Args:
        r: Realized R-multiples
    
    Returns:
        Sample weights array ∈ [0.5, 3.0]
    """
    r = np.asarray(r, dtype=float)
    w = np.ones_like(r, dtype=float)
    
    # 1. Magnitude weighting
    r_abs = np.abs(r)
    r_clip = np.clip(r_abs, 0, 2.5)
    w += 0.6 * r_clip
    
    # 2. Noise suppression
    noise_mask = (r_abs < 0.2)
    w[noise_mask] *= 0.7
    
    # 3. Full loss emphasis
    full_loss_mask = (r <= -0.99)
    w[full_loss_mask] *= 1.3
    
    # Final clipping
    w = np.clip(w, 0.5, 3.0)
    
    return w

# =============================================================================
# DATA LOADING & VALIDATION
# =============================================================================

def load_and_validate_data() -> pd.DataFrame:
    """
    Load dataset and perform sanity checks.
    
    Returns:
        Validated DataFrame
    
    Raises:
        ValueError: If data validation fails
    """
    print(f"\n{'='*70}")
    print("📂 LOADING AND VALIDATING DATA")
    print(f"{'='*70}")
    
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Data file not found: {DATA_FILE}")
    
    df = pd.read_excel(DATA_FILE)
    print(f"   Loaded: {len(df):,} samples from {DATA_FILE}")
    
    # Validate required columns
    required_cols = ["Timestamp", REALIZED_R_COL, OUTCOME_COL]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    # Parse timestamp
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    
    # Validate R distribution
    r = df[REALIZED_R_COL].dropna()
    
    print(f"\n   Dataset Statistics:")
    print(f"      Date range: {df['Timestamp'].min()} to {df['Timestamp'].max()}")
    print(f"      Total samples: {len(df):,}")
    print(f"      Missing R values: {df[REALIZED_R_COL].isna().sum()}")
    
    print(f"\n   Realized R Distribution:")
    print(f"      Mean: {r.mean():+.3f}R")
    print(f"      Median: {r.median():+.3f}R")
    print(f"      Std: {r.std():.3f}R")
    print(f"      Min: {r.min():+.3f}R")
    print(f"      Max: {r.max():+.3f}R")
    
    # Sanity checks
    suspicious_count = 0
    
    if (r < -1.5).any() or (r > 3.5).any():
        n_outliers = ((r < -1.5) | (r > 3.5)).sum()
        print(f"      ⚠️  WARNING: {n_outliers} R values outside expected [-1.5, +3.5] range")
        suspicious_count += 1
    
    winners = df[df[OUTCOME_COL] == 1][REALIZED_R_COL]
    losers = df[df[OUTCOME_COL] == 0][REALIZED_R_COL]
    
    if (winners < 0).any():
        n_bad = (winners < 0).sum()
        print(f"      ⚠️  WARNING: {n_bad} winning trades with R < 0 (label mismatch)")
        suspicious_count += 1
    
    if (losers > 0.5).any():
        n_bad = (losers > 0.5).sum()
        print(f"      ⚠️  WARNING: {n_bad} losing trades with R > 0.5 (label mismatch)")
        suspicious_count += 1
    
    if suspicious_count > 0:
        print(f"\n   ⚠️  {suspicious_count} sanity check(s) failed - review data quality")
    else:
        print(f"\n   ✅ All sanity checks passed")
    
    return df


def prepare_features(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Identify feature columns and categorical features.
    
    Args:
        df: Full dataset
    
    Returns:
        (feature_columns, categorical_features)
    """
    feature_cols = [col for col in df.columns if col not in EXCLUDE_COLS]
    
    cat_feats = []
    for col in feature_cols:
        if pd.api.types.is_object_dtype(df[col]) or \
           pd.api.types.is_categorical_dtype(df[col]) or \
           pd.api.types.is_bool_dtype(df[col]):
            cat_feats.append(col)
        elif pd.api.types.is_integer_dtype(df[col]) and df[col].nunique() <= 20:
            cat_feats.append(col)
    
    print(f"\n   Feature Configuration:")
    print(f"      Total features: {len(feature_cols)}")
    print(f"      Categorical: {len(cat_feats)}")
    print(f"      Numeric: {len(feature_cols) - len(cat_feats)}")
    
    return feature_cols, cat_feats

# =============================================================================
# TIME-SERIES CROSS-VALIDATION (FIXED - EMBARGO PERIOD)
# =============================================================================

def generate_walk_forward_splits(
    df: pd.DataFrame,
    initial_train_months: int,
    val_months: int,
    step_months: int,
    embargo_days: int = 5,
) -> List[Tuple[pd.Index, pd.Index]]:
    """
    Generate time-series walk-forward splits with embargo period.
    
    FIXED: Adds gap between training and validation to prevent leakage
    from autocorrelated features (RSI, ATR, etc.)
    
    Strategy: Expanding window with embargo
    - Start with initial_train_months
    - Skip embargo_days
    - Validate on next val_months
    - Expand training window by step_months
    
    Args:
        df: Full dataset (must be time-sorted)
        initial_train_months: Initial training window size
        val_months: Validation window size
        step_months: How far to slide forward each fold
        embargo_days: Gap between train end and val start (prevents leakage)
    
    Returns:
        List of (train_idx, val_idx) tuples
    """
    df = df.sort_values("Timestamp").reset_index(drop=True)
    
    splits = []
    start_date = df["Timestamp"].min()
    
    current_train_end = start_date + relativedelta(months=initial_train_months)
    
    fold_id = 0
    while True:
        # Add embargo gap AFTER training period
        val_start = current_train_end + pd.Timedelta(days=embargo_days)
        val_end = val_start + relativedelta(months=val_months)
        
        # Check if we have enough data
        if val_end > df["Timestamp"].max():
            break
        
        # Training: everything before train_end
        train_mask = (df["Timestamp"] < current_train_end)
        
        # Validation: after embargo, within val window
        val_mask = (df["Timestamp"] >= val_start) & (df["Timestamp"] < val_end)
        
        train_idx = df[train_mask].index
        val_idx = df[val_mask].index
        
        if len(train_idx) < 100 or len(val_idx) < 10:
            break
        
        splits.append((train_idx, val_idx))
        
        # Expand training window
        current_train_end += relativedelta(months=step_months)
        fold_id += 1
    
    return splits

# =============================================================================
# TRAINING LOOP
# =============================================================================

def train_fold(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    w_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    w_val: np.ndarray,
    params: Dict,
    cat_feats: List[str],
    seed: int,
) -> Tuple[lgb.Booster, int]:
    """
    Train a single model on one fold with early stopping.
    
    Args:
        X_train: Training features
        y_train: Training targets (transformed)
        w_train: Training sample weights
        X_val: Validation features
        y_val: Validation targets (transformed)
        w_val: Validation sample weights
        params: LightGBM parameters
        cat_feats: Categorical feature names
        seed: Random seed
    
    Returns:
        (trained_model, best_iteration)
    """
    params_copy = params.copy()
    params_copy.update({
        "seed": seed,
        "bagging_seed": seed,
        "feature_fraction_seed": seed,
    })
    
    dtrain = lgb.Dataset(
        X_train,
        label=y_train,
        weight=w_train,
        categorical_feature=cat_feats,
        free_raw_data=False,
    )
    
    dval = lgb.Dataset(
        X_val,
        label=y_val,
        weight=w_val,
        categorical_feature=cat_feats,
        reference=dtrain,
        free_raw_data=False,
    )
    
    callbacks = [
        lgb.early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False),
    ]
    
    model = lgb.train(
        params_copy,
        dtrain,
        num_boost_round=MAX_BOOST_ROUNDS,
        valid_sets=[dval],
        callbacks=callbacks,
    )
    
    best_iter = model.best_iteration if model.best_iteration > 0 else MAX_BOOST_ROUNDS
    
    return model, best_iter


def compute_imputation_values(X: pd.DataFrame, cat_feats: List[str]) -> Dict:
    """
    Compute imputation values for all features.
    Ensures values are compatible with JSON serialization.
    """
    imputation_config = {}

    def to_jsonable(val):
        # returns a value guaranteed to be json-serializable (cast numpy types to Python builtins)
        if isinstance(val, (np.generic, np.ndarray)):
            return val.item()
        return val

    for col in X.columns:
        if col in cat_feats:
            mode_val = X[col].mode()
            value = mode_val[0] if len(mode_val) > 0 else "MISSING"
            value = to_jsonable(value)
            imputation_config[col] = {
                "type": "mode",
                "value": value,
            }
        else:
            value = X[col].median()
            value = to_jsonable(value)
            imputation_config[col] = {
                "type": "median",
                "value": value,
            }

    return imputation_config


def apply_imputation(X: pd.DataFrame, imputation_config: Dict, cat_feats: List[str]) -> pd.DataFrame:
    """
    Apply saved imputation configuration to features.
    
    Args:
        X: Feature matrix
        imputation_config: Imputation configuration from compute_imputation_values()
        cat_feats: List of categorical feature names
    
    Returns:
        Imputed feature matrix
    """
    X = X.copy()
    
    for col, config in imputation_config.items():
        if col not in X.columns:
            continue
            
        X[col] = X[col].fillna(config["value"])
        
        if col in cat_feats:
            X[col] = X[col].astype('category')
    
    return X


def train_ensemble() -> Dict:
    """
    Main training loop: walk-forward CV with optional bagging.
    
    IMPROVEMENTS:
    - Asymmetric transform reduces bias
    - Embargo period prevents leakage
    - Per-fold expectancy tracking
    - Saved imputation config for production
    
    Returns:
        Dictionary containing:
        - models: List of trained LightGBM models (1 or 5)
        - oos_predictions: DataFrame with OOS predictions and actuals
        - metadata: Training configuration and metrics
        - imputation_config: Imputation values for production
    """
    print(f"\n{'='*70}")
    print("🚀 STARTING ENSEMBLE TRAINING")
    print(f"{'='*70}")
    
    # Load data
    df = load_and_validate_data()
    
    # Filter to training period
    train_mask = (df["Timestamp"] >= TRAIN_START) & (df["Timestamp"] <= TRAIN_END)
    df_train = df[train_mask].copy()
    
    print(f"\n   Training Period: {TRAIN_START} to {TRAIN_END}")
    print(f"   Training samples: {len(df_train):,}")
    print(f"   Embargo period: {EMBARGO_DAYS} days")
    
    # Prepare features
    feature_cols, cat_feats = prepare_features(df_train)
    
    # Extract targets
    r_values = df_train[REALIZED_R_COL].to_numpy()
    y_transformed = transform_r_to_target(r_values)
    sample_weights = build_sample_weights(r_values)
    
    print(f"\n   Target Statistics (Transformed):")
    print(f"      Mean: {y_transformed.mean():+.4f}")
    print(f"      Std: {y_transformed.std():.4f}")
    print(f"      Min: {y_transformed.min():+.4f}")
    print(f"      Max: {y_transformed.max():+.4f}")
    
    print(f"\n   Sample Weight Statistics:")
    print(f"      Mean: {sample_weights.mean():.3f}")
    print(f"      Min: {sample_weights.min():.3f}")
    print(f"      Max: {sample_weights.max():.3f}")
    
    # Generate walk-forward splits with embargo
    splits = generate_walk_forward_splits(
        df_train,
        initial_train_months=INITIAL_TRAIN_MONTHS,
        val_months=VAL_MONTHS,
        step_months=WALK_FORWARD_STEP,
        embargo_days=EMBARGO_DAYS,
    )
    
    print(f"\n   Walk-Forward Splits: {len(splits)} folds")
    
    # Storage for OOS predictions
    oos_results = []
    best_iterations = []
    
    # Training loop
    print(f"\n{'='*70}")
    print("📊 WALK-FORWARD TRAINING (WITH EMBARGO)")
    print(f"{'='*70}")
    
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        fold_train_start = df_train.loc[train_idx, "Timestamp"].min()
        fold_train_end = df_train.loc[train_idx, "Timestamp"].max()
        fold_val_start = df_train.loc[val_idx, "Timestamp"].min()
        fold_val_end = df_train.loc[val_idx, "Timestamp"].max()
        
        # Compute embargo gap
        embargo_gap = (fold_val_start - fold_train_end).days
        
        print(f"\n   Fold {fold_idx:02d}:")
        print(f"      Train: {fold_train_start.strftime('%Y-%m-%d')} to {fold_train_end.strftime('%Y-%m-%d')} ({len(train_idx):,} samples)")
        print(f"      Embargo: {embargo_gap} days")
        print(f"      Val:   {fold_val_start.strftime('%Y-%m-%d')} to {fold_val_end.strftime('%Y-%m-%d')} ({len(val_idx):,} samples)")
        
        # Extract fold data
        X_train_fold = df_train.loc[train_idx, feature_cols].copy()
        y_train_fold = y_transformed[train_idx]
        w_train_fold = sample_weights[train_idx]
        
        X_val_fold = df_train.loc[val_idx, feature_cols].copy()
        y_val_fold = y_transformed[val_idx]
        w_val_fold = sample_weights[val_idx]
        
        # Compute and apply imputation
        fold_imputation = compute_imputation_values(X_train_fold, cat_feats)
        X_train_fold = apply_imputation(X_train_fold, fold_imputation, cat_feats)
        X_val_fold = apply_imputation(X_val_fold, fold_imputation, cat_feats)
        
        # Train model(s)
        fold_preds = []
        fold_iterations = []
        
        for bag_idx in range(NUM_BAGS):
            seed = SEED_START + fold_idx * 100 + bag_idx
            
            model, best_iter = train_fold(
                X_train_fold, y_train_fold, w_train_fold,
                X_val_fold, y_val_fold, w_val_fold,
                BASE_PARAMS, cat_feats, seed,
            )
            
            preds_transformed = model.predict(X_val_fold)
            fold_preds.append(preds_transformed)
            fold_iterations.append(best_iter)
        
        # Average predictions (if bagging)
        avg_pred_transformed = np.mean(fold_preds, axis=0)
        avg_pred_r = inverse_transform(avg_pred_transformed)
        
        # Actual R values
        actual_r = df_train.loc[val_idx, REALIZED_R_COL].to_numpy()
        
        # Validation metrics
        val_rmse = np.sqrt(mean_squared_error(y_val_fold, avg_pred_transformed))
        val_mae = mean_absolute_error(actual_r, avg_pred_r)
        val_mean_pred_r = np.mean(avg_pred_r)
        val_mean_actual_r = np.mean(actual_r)
        
        median_best_iter = int(np.median(fold_iterations))
        best_iterations.extend(fold_iterations)
        
        # NEW: Per-fold expectancy tracking
        trades_above_zero = (avg_pred_r > 0)
        if trades_above_zero.sum() >= 10:
            subset_actual = actual_r[trades_above_zero]
            fold_expectancy = subset_actual.mean()
            fold_hit_rate = (subset_actual > 0).mean()
            fold_n_trades = trades_above_zero.sum()
        else:
            fold_expectancy = np.nan
            fold_hit_rate = np.nan
            fold_n_trades = 0
        
        print(f"      {'Models' if NUM_BAGS > 1 else 'Model'}: {NUM_BAGS} | Median best_iter: {median_best_iter}")
        print(f"      Val RMSE (transformed): {val_rmse:.4f}")
        print(f"      Val MAE (R-space): {val_mae:.3f}R")
        print(f"      Predicted E[R]: {val_mean_pred_r:+.3f}R | Actual: {val_mean_actual_r:+.3f}R")
        
        if not np.isnan(fold_expectancy):
            print(f"      Pred>0 filter: {fold_n_trades} trades | E[R]={fold_expectancy:+.3f}R | Hit={fold_hit_rate*100:.1f}%")
        
        # Store OOS predictions
        for idx_pos, idx_orig in enumerate(val_idx):
            oos_results.append({
                "fold": fold_idx,
                "index": idx_orig,
                "timestamp": df_train.loc[idx_orig, "Timestamp"],
                "predicted_r": avg_pred_r[idx_pos],
                "actual_r": actual_r[idx_pos],
            })
    
    # Convert OOS results to DataFrame
    oos_df = pd.DataFrame(oos_results).sort_values("timestamp").reset_index(drop=True)
    
    print(f"\n{'='*70}")
    print("📈 OOS VALIDATION SUMMARY")
    print(f"{'='*70}")
    
    oos_pred = oos_df["predicted_r"].to_numpy()
    oos_actual = oos_df["actual_r"].to_numpy()
    
    oos_rmse = np.sqrt(mean_squared_error(oos_actual, oos_pred))
    oos_mae = mean_absolute_error(oos_actual, oos_pred)
    oos_corr = np.corrcoef(oos_pred, oos_actual)[0, 1]
    
    print(f"   Total OOS samples: {len(oos_df):,}")
    print(f"   RMSE: {oos_rmse:.3f}R")
    print(f"   MAE: {oos_mae:.3f}R")
    print(f"   Correlation: {oos_corr:.4f}")
    print(f"   Predicted E[R]: {oos_pred.mean():+.3f}R")
    print(f"   Actual E[R]: {oos_actual.mean():+.3f}R")
    print(f"   Prediction bias: {(oos_pred.mean() - oos_actual.mean()):+.3f}R")
    
    # Final training on full data
    print(f"\n{'='*70}")
    print("🔧 FINAL TRAINING ON FULL DATASET")
    print(f"{'='*70}")
    
    X_full = df_train[feature_cols].copy()
    y_full = y_transformed
    w_full = sample_weights
    
    # Compute imputation config for production
    production_imputation = compute_imputation_values(X_full, cat_feats)
    X_full = apply_imputation(X_full, production_imputation, cat_feats)
    
    # Determine final number of boosting rounds
    median_best_iter = int(np.median(best_iterations))
    final_rounds = int(median_best_iter * 1.1)  # 10% buffer
    
    print(f"   Median best iteration across folds: {median_best_iter}")
    print(f"   Final boosting rounds: {final_rounds}")
    
    # Train final model(s)
    final_params = BASE_PARAMS.copy()
    final_models = []
    
    for bag_idx in range(NUM_BAGS):
        seed = SEED_START + 9999 + bag_idx
        
        params_final = final_params.copy()
        params_final.update({
            "seed": seed,
            "bagging_seed": seed,
            "feature_fraction_seed": seed,
        })
        
        dtrain_final = lgb.Dataset(
            X_full,
            label=y_full,
            weight=w_full,
            categorical_feature=cat_feats,
        )
        
        model_final = lgb.train(
            params_final,
            dtrain_final,
            num_boost_round=final_rounds,
        )
        
        final_models.append(model_final)
        print(f"      {'Model' if NUM_BAGS == 1 else f'Bag {bag_idx}'}: Trained {final_rounds} rounds")
    
    # Metadata
    metadata = {
        "instrument": INSTRUMENT,
        "direction": DIRECTION,
        "model_type": f"LightGBM Regression {'Single Model' if USE_SINGLE_MODEL else 'Ensemble'}",
        "training_date": datetime.now().isoformat(),
        "training_period": f"{TRAIN_START} to {TRAIN_END}",
        "num_samples": len(df_train),
        "num_features": len(feature_cols),
        "num_categorical": len(cat_feats),
        "feature_columns": feature_cols,
        "categorical_features": cat_feats,
        "num_bags": NUM_BAGS,
        "bagging_fraction": BAGGING_FRACTION if not USE_SINGLE_MODEL else None,
        "feature_fraction": FEATURE_FRACTION,
        "final_boosting_rounds": final_rounds,
        "median_best_iteration": median_best_iter,
        "transform_type": "asymmetric",
        "target_column": REALIZED_R_COL,
        "embargo_days": EMBARGO_DAYS,
        "oos_metrics": {
            "rmse": float(oos_rmse),
            "mae": float(oos_mae),
            "correlation": float(oos_corr),
            "predicted_mean_r": float(oos_pred.mean()),
            "actual_mean_r": float(oos_actual.mean()),
            "prediction_bias": float(oos_pred.mean() - oos_actual.mean()),
        },
        "base_params": BASE_PARAMS,
    }
    
    return {
        "models": final_models,
        "oos_predictions": oos_df,
        "metadata": metadata,
        "feature_cols": feature_cols,
        "cat_feats": cat_feats,
        "imputation_config": production_imputation,
    }

# =============================================================================
# SAVE ARTIFACTS
# =============================================================================

def save_model_artifacts(results: Dict):
    """
    Save trained model and metadata to disk.
    
    IMPROVED: Now saves imputation config for production consistency.
    
    Args:
        results: Output from train_ensemble()
    """
    print(f"\n{'='*70}")
    print("💾 SAVING MODEL ARTIFACTS")
    print(f"{'='*70}")
    
    # Save model(s)
    for i, model in enumerate(results["models"]):
        if NUM_BAGS == 1:
            model_path = os.path.join(OUTPUT_DIR, "model.txt")
            model.save_model(model_path)
            print(f"   Saved: model.txt")
        else:
            model_path = os.path.join(OUTPUT_DIR, f"model_bag_{i}.txt")
            model.save_model(model_path)
            print(f"   Saved: model_bag_{i}.txt")
    
    # Save metadata
    metadata_path = os.path.join(OUTPUT_DIR, "model_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(results["metadata"], f, indent=2)
    print(f"   Saved: model_metadata.json")
    
    # Save imputation config (NEW - for production)
    imputation_path = os.path.join(OUTPUT_DIR, "imputation_config.json")
    with open(imputation_path, "w") as f:
        json.dump(results["imputation_config"], f, indent=2)
    print(f"   Saved: imputation_config.json")
    
    # Save OOS predictions
    oos_path = os.path.join(OUTPUT_DIR, "oos_predictions.csv")
    results["oos_predictions"].to_csv(oos_path, index=False)
    print(f"   Saved: oos_predictions.csv")
    
    # Save feature importance
    importances = []
    for model in results["models"]:
        importances.append(model.feature_importance(importance_type='gain'))
    
    avg_importance = np.mean(importances, axis=0)
    
    importance_df = pd.DataFrame({
        "feature": results["feature_cols"],
        "importance": avg_importance,
    }).sort_values("importance", ascending=False)
    
    importance_path = os.path.join(OUTPUT_DIR, "feature_importance.csv")
    importance_df.to_csv(importance_path, index=False)
    print(f"   Saved: feature_importance.csv")
    
    print(f"\n   Top 10 Features:")
    for idx, row in importance_df.head(10).iterrows():
        print(f"      {row['feature']:30s}: {row['importance']:10.1f}")
    
    print(f"\n   ✅ All artifacts saved to: {OUTPUT_DIR}")

# =============================================================================
# MAIN
# =============================================================================

def main():
    """Execute full training pipeline."""
    print(f"\n{'='*70}")
    print("🚀 REGRESSION MODEL TRAINING PIPELINE (FIXED)")
    print(f"{'='*70}")
    print(f"   Instrument: {INSTRUMENT} {DIRECTION}")
    print(f"   Training Period: {TRAIN_START} to {TRAIN_END}")
    print(f"   Output Directory: {OUTPUT_DIR}")
    print(f"   Model Type: {'Single Model' if USE_SINGLE_MODEL else f'{NUM_BAGS}-Bag Ensemble'}")
    print(f"   Embargo Period: {EMBARGO_DAYS} days")
    
    # Train ensemble
    results = train_ensemble()
    
    # Save artifacts
    save_model_artifacts(results)
    
    print(f"\n{'='*70}")
    print("✅ TRAINING COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()