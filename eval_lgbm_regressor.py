"""
evaluate_regression_fixed.py

Production-grade evaluation script for regression-based trade quality model.
FIXED VERSION - Improved threshold selection, bias monitoring, statistical rigor.

Key improvements:
- Asymmetric transform (matches training)
- Loads imputation config for consistent preprocessing
- Penalizes unrealistic thresholds (>90% hit rate)
- Minimum sample size enforcement
- Prediction uncertainty diagnostics (if bagged)

Author: Systematic Trading Research
Date: 2026-01-10 (Fixed)
"""

import os
import json
import warnings
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error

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
MODEL_DIR = f"{BASE_DIR}\\training\\outputs\\Regression_Production_Fixed\\{INSTRUMENT.lower()}_{DIRECTION.lower()}"

# Test period
TEST_START = "2025-01-01"
TEST_END = "2025-12-31"

# Target column
REALIZED_R_COL = "Exit_R"

# Threshold sweep configuration
MIN_TRADES_PER_DAY = 0.3
MAX_TRADES_PER_DAY = 5.0
MIN_TRADES_TOTAL = 100  # Increased from 50 for statistical rigor

# Plotting style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (14, 10)

# =============================================================================
# TARGET TRANSFORM (MUST MATCH TRAINING)
# =============================================================================

def inverse_transform(target: np.ndarray) -> np.ndarray:
    """
    Inverse of asymmetric transform (matches training).
    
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

# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model_and_metadata() -> Dict:
    """
    Load trained model(s), metadata, and imputation config.
    
    IMPROVED: Now loads imputation config for production consistency.
    
    Returns:
        Dictionary with models, metadata, feature config, imputation
    """
    print(f"\n{'='*70}")
    print("📂 LOADING MODEL")
    print(f"{'='*70}")
    
    metadata_path = os.path.join(MODEL_DIR, "model_metadata.json")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")
    
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    
    print(f"   Model: {metadata['model_type']}")
    print(f"   Trained: {metadata['training_date']}")
    print(f"   Training Period: {metadata['training_period']}")
    print(f"   Features: {metadata['num_features']}")
    print(f"   Transform: {metadata.get('transform_type', 'legacy')}")
    print(f"   Embargo: {metadata.get('embargo_days', 0)} days")
    
    # Load model(s)
    bag_models = []
    num_bags = metadata.get('num_bags', 1)
    
    if num_bags == 1:
        # Single model
        model_path = os.path.join(MODEL_DIR, "model.txt")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        model = lgb.Booster(model_file=model_path)
        bag_models.append(model)
    else:
        # Bagged models
        for i in range(num_bags):
            model_path = os.path.join(MODEL_DIR, f"model_bag_{i}.txt")
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found: {model_path}")
            model = lgb.Booster(model_file=model_path)
            bag_models.append(model)
    
    print(f"   ✅ Loaded {len(bag_models)} model(s)")
    
    # Load imputation config (NEW)
    imputation_path = os.path.join(MODEL_DIR, "imputation_config.json")
    if os.path.exists(imputation_path):
        with open(imputation_path, "r") as f:
            imputation_config = json.load(f)
        print(f"   ✅ Loaded imputation config")
    else:
        print(f"   ⚠️  No imputation config found - using fallback strategy")
        imputation_config = None
    
    return {
        "models": bag_models,
        "metadata": metadata,
        "feature_cols": metadata["feature_columns"],
        "cat_feats": metadata["categorical_features"],
        "imputation_config": imputation_config,
    }


def load_test_data() -> pd.DataFrame:
    """
    Load and validate test dataset.
    
    Returns:
        Test DataFrame
    """
    print(f"\n{'='*70}")
    print("📂 LOADING TEST DATA")
    print(f"{'='*70}")
    
    df = pd.read_excel(DATA_FILE)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    
    test_mask = (df["Timestamp"] >= TEST_START) & (df["Timestamp"] <= TEST_END)
    test_df = df[test_mask].copy().reset_index(drop=True)
    
    print(f"   Test Period: {TEST_START} to {TEST_END}")
    print(f"   Test samples: {len(test_df):,}")
    print(f"   Date range: {test_df['Timestamp'].min()} to {test_df['Timestamp'].max()}")
    
    if len(test_df) == 0:
        raise ValueError("No test data found in specified period")
    
    return test_df

# =============================================================================
# PREDICTION
# =============================================================================

def apply_imputation(X: pd.DataFrame, imputation_config: Optional[Dict], cat_feats: List[str]) -> pd.DataFrame:
    """
    Apply saved imputation configuration to features.
    
    Args:
        X: Feature matrix
        imputation_config: Imputation configuration (or None for fallback)
        cat_feats: List of categorical feature names
    
    Returns:
        Imputed feature matrix
    """
    X = X.copy()
    
    if imputation_config is not None:
        # Use saved config
        for col, config in imputation_config.items():
            if col not in X.columns:
                continue
            X[col] = X[col].fillna(config["value"])
            if col in cat_feats:
                X[col] = X[col].astype('category')
    else:
        # Fallback: use median/mode from test set
        for col in X.columns:
            if col in cat_feats:
                mode_val = X[col].mode()
                fill_val = mode_val[0] if len(mode_val) > 0 else "MISSING"
                X[col] = X[col].fillna(fill_val)
                X[col] = X[col].astype('category')
            else:
                median_val = X[col].median()
                X[col] = X[col].fillna(median_val)
    
    return X


def predict_ensemble(models: List[lgb.Booster], X: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Generate ensemble predictions with optional uncertainty.
    
    IMPROVED: Now returns prediction standard deviation for uncertainty analysis.
    
    Args:
        models: List of trained models
        X: Feature matrix
    
    Returns:
        (predicted_r, prediction_std) - std is None if single model
    """
    preds_transformed = []
    
    for model in models:
        pred_t = model.predict(X)
        preds_transformed.append(pred_t)
    
    # Average in transformed space
    avg_pred_t = np.mean(preds_transformed, axis=0)
    
    # Compute std if multiple models
    if len(models) > 1:
        std_pred_t = np.std(preds_transformed, axis=0)
    else:
        std_pred_t = None
    
    # Inverse transform
    pred_r = inverse_transform(avg_pred_t)
    
    return pred_r, std_pred_t

# =============================================================================
# THRESHOLD ANALYSIS (IMPROVED)
# =============================================================================

def compute_threshold_sweep(
    pred_r: np.ndarray,
    actual_r: np.ndarray,
    timestamps: pd.Series,
    min_tpd: float = MIN_TRADES_PER_DAY,
    max_tpd: float = MAX_TRADES_PER_DAY,
    min_trades: int = MIN_TRADES_TOTAL,
) -> pd.DataFrame:
    """
    Sweep prediction thresholds and compute expectancy metrics.
    
    Args:
        pred_r: Predicted E[R] array
        actual_r: Actual realized R array
        timestamps: Timestamp series
        min_tpd: Minimum trades per day filter
        max_tpd: Maximum trades per day filter
        min_trades: Minimum total trades filter
    
    Returns:
        DataFrame with threshold sweep results
    """
    # Generate threshold candidates
    thresholds = np.percentile(pred_r, np.linspace(0, 99, 200))
    thresholds = np.unique(np.concatenate([thresholds, [0.0, 0.1, 0.2, 0.5]]))
    thresholds.sort()
    
    n_days = timestamps.dt.normalize().nunique()
    
    results = []
    
    for thresh in thresholds:
        mask = (pred_r >= thresh)
        n_trades = mask.sum()
        
        if n_trades == 0:
            continue
        
        tpd = n_trades / n_days
        
        # Apply frequency filters
        if tpd < min_tpd or tpd > max_tpd:
            continue
        if n_trades < min_trades:
            continue
        
        # Compute metrics
        trades_actual_r = actual_r[mask]
        trades_pred_r = pred_r[mask]
        
        mean_actual_r = float(np.mean(trades_actual_r))
        median_actual_r = float(np.median(trades_actual_r))
        std_actual_r = float(np.std(trades_actual_r))
        
        mean_pred_r = float(np.mean(trades_pred_r))
        
        # Hit rate
        hit_rate = float(np.mean(trades_actual_r > 0))
        
        # Tail performance
        pct_ge_05r = float(np.mean(trades_actual_r >= 0.5))
        pct_ge_1r = float(np.mean(trades_actual_r >= 1.0))
        pct_ge_2r = float(np.mean(trades_actual_r >= 2.0))
        
        # Sharpe-like ratio
        sharpe = mean_actual_r / std_actual_r if std_actual_r > 0 else 0.0
        
        # Coverage
        coverage = float(n_trades / len(pred_r))
        
        # Prediction error
        pred_error = mean_actual_r - mean_pred_r
        
        results.append({
            "threshold": thresh,
            "n_trades": int(n_trades),
            "trades_per_day": tpd,
            "coverage": coverage,
            "mean_actual_r": mean_actual_r,
            "median_actual_r": median_actual_r,
            "std_actual_r": std_actual_r,
            "sharpe": sharpe,
            "mean_pred_r": mean_pred_r,
            "pred_error": pred_error,
            "hit_rate": hit_rate,
            "pct_r_ge_0.5": pct_ge_05r,
            "pct_r_ge_1.0": pct_ge_1r,
            "pct_r_ge_2.0": pct_ge_2r,
        })
    
    df = pd.DataFrame(results)
    
    # Sort by Sharpe ratio
    df = df.sort_values("sharpe", ascending=False).reset_index(drop=True)
    
    return df


def select_production_threshold(sweep_df: pd.DataFrame, min_sample_size: int = 100) -> Dict:
    """
    Select recommended production threshold with statistical rigor.
    
    IMPROVED: Now penalizes unrealistic hit rates and enforces minimum sample size.
    
    Strategy:
    1. Filter to thresholds with >= min_sample_size trades
    2. Penalize thresholds with suspiciously high hit rates (> 90%)
    3. Select best Sharpe after penalty
    
    Args:
        sweep_df: Output from compute_threshold_sweep
        min_sample_size: Minimum trades required for threshold
    
    Returns:
        Dictionary with selected threshold and diagnostics
    """
    if len(sweep_df) == 0:
        return {
            "threshold": None,
            "status": "NO_VALID_THRESHOLDS",
        }
    
    # Filter insufficient sample size
    sweep_df = sweep_df[sweep_df["n_trades"] >= min_sample_size].copy()
    
    if len(sweep_df) == 0:
        return {
            "threshold": None,
            "status": "INSUFFICIENT_TRADES",
            "message": f"No thresholds with >= {min_sample_size} trades",
        }
    
    # Penalize unrealistic hit rates (likely overfit)
    sweep_df["sharpe_adjusted"] = sweep_df["sharpe"].copy()
    unrealistic = (sweep_df["hit_rate"] > 0.90)
    sweep_df.loc[unrealistic, "sharpe_adjusted"] *= 0.5  # 50% penalty
    
    if unrealistic.sum() > 0:
        print(f"\n   ⚠️  Penalized {unrealistic.sum()} thresholds with hit rate > 90%")
    
    # Re-sort by adjusted Sharpe
    sweep_df = sweep_df.sort_values("sharpe_adjusted", ascending=False).reset_index(drop=True)
    best_row = sweep_df.iloc[0]
    
    return {
        "threshold": float(best_row["threshold"]),
        "n_trades": int(best_row["n_trades"]),
        "trades_per_day": float(best_row["trades_per_day"]),
        "expected_r": float(best_row["mean_actual_r"]),
        "sharpe": float(best_row["sharpe"]),
        "sharpe_adjusted": float(best_row["sharpe_adjusted"]),
        "hit_rate": float(best_row["hit_rate"]),
        "status": "OK",
    }

# =============================================================================
# DIAGNOSTIC PLOTS
# =============================================================================

def create_diagnostic_plots(
    pred_r: np.ndarray,
    actual_r: np.ndarray,
    sweep_df: pd.DataFrame,
    selected_threshold: Dict,
    pred_std: Optional[np.ndarray] = None,
):
    """
    Generate comprehensive diagnostic plots.
    
    IMPROVED: Now includes prediction uncertainty plot if available.
    
    Args:
        pred_r: Predicted E[R]
        actual_r: Actual R
        sweep_df: Threshold sweep results
        selected_threshold: Selected production threshold info
        pred_std: Prediction standard deviation (optional)
    """
    # Adjust grid if we have uncertainty data
    has_uncertainty = (pred_std is not None)
    n_rows = 3 if not has_uncertainty else 4
    
    fig = plt.figure(figsize=(18, 4 * n_rows))
    gs = fig.add_gridspec(n_rows, 3, hspace=0.3, wspace=0.3)
    
    fig.suptitle(
        f"{INSTRUMENT} {DIRECTION} - Regression Model Evaluation (FIXED) ({TEST_START} to {TEST_END})",
        fontsize=16,
        fontweight="bold",
    )
    
    # 1. Prediction vs Actual Scatter
    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(pred_r, actual_r, alpha=0.3, s=10)
    ax.plot([-1, 3], [-1, 3], 'r--', label='Perfect prediction')
    ax.set_xlabel('Predicted E[R]')
    ax.set_ylabel('Actual R')
    ax.set_title('Prediction vs Actual')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Distribution comparison
    ax = fig.add_subplot(gs[0, 1])
    ax.hist(pred_r, bins=50, alpha=0.7, label='Predictions', density=True)
    ax.hist(actual_r, bins=50, alpha=0.5, label='Actual', density=True)
    ax.axvline(0, color='r', linestyle='--', linewidth=1, label='R=0')
    ax.set_xlabel('R-multiple')
    ax.set_ylabel('Density')
    ax.set_title('Distribution Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Residuals
    ax = fig.add_subplot(gs[0, 2])
    residuals = actual_r - pred_r
    ax.scatter(pred_r, residuals, alpha=0.3, s=10)
    ax.axhline(0, color='r', linestyle='--')
    ax.set_xlabel('Predicted E[R]')
    ax.set_ylabel('Residual (Actual - Predicted)')
    ax.set_title('Residual Plot')
    ax.grid(True, alpha=0.3)
    
    # 4. Threshold → Expectancy curve
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(sweep_df["threshold"], sweep_df["mean_actual_r"], 'b-', linewidth=2)
    ax.axhline(0, color='r', linestyle='--', linewidth=1)
    if selected_threshold["status"] == "OK":
        ax.axvline(selected_threshold["threshold"], color='g', linestyle='--', 
                   linewidth=2, label=f"Selected: {selected_threshold['threshold']:.2f}")
    ax.set_xlabel('Prediction Threshold')
    ax.set_ylabel('Realized E[R]')
    ax.set_title('Threshold → Expectancy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 5. Coverage vs Expectancy
    ax = fig.add_subplot(gs[1, 1])
    ax.scatter(sweep_df["coverage"] * 100, sweep_df["mean_actual_r"], 
               c=sweep_df["sharpe"], cmap='viridis', s=50)
    ax.set_xlabel('Coverage (%)')
    ax.set_ylabel('Realized E[R]')
    ax.set_title('Coverage vs Expectancy (color=Sharpe)')
    cbar = plt.colorbar(ax.collections[0], ax=ax)
    cbar.set_label('Sharpe Ratio')
    ax.grid(True, alpha=0.3)
    
    # 6. Trades per Day vs Expectancy
    ax = fig.add_subplot(gs[1, 2])
    ax.scatter(sweep_df["trades_per_day"], sweep_df["mean_actual_r"], 
               c=sweep_df["sharpe"], cmap='viridis', s=50)
    ax.set_xlabel('Trades Per Day')
    ax.set_ylabel('Realized E[R]')
    ax.set_title('Frequency vs Expectancy (color=Sharpe)')
    cbar = plt.colorbar(ax.collections[0], ax=ax)
    cbar.set_label('Sharpe Ratio')
    ax.grid(True, alpha=0.3)
    
    # 7. Cumulative R sorted by prediction
    ax = fig.add_subplot(gs[2, 0])
    sorted_idx = np.argsort(pred_r)[::-1]
    cumulative_r = np.cumsum(actual_r[sorted_idx])
    ax.plot(cumulative_r, linewidth=2)
    ax.set_xlabel('Trade Number (sorted by prediction)')
    ax.set_ylabel('Cumulative R')
    ax.set_title('Cumulative R (Sorted by Prediction)')
    ax.axhline(0, color='r', linestyle='--', linewidth=1)
    ax.grid(True, alpha=0.3)
    
    # 8. Hit Rate by Prediction Decile
    ax = fig.add_subplot(gs[2, 1])
    deciles = pd.qcut(pred_r, q=10, labels=False, duplicates='drop')
    hit_rates = []
    mean_r_by_decile = []
    for d in range(10):
        mask = (deciles == d)
        if mask.sum() > 0:
            hr = float(np.mean(actual_r[mask] > 0))
            mr = float(np.mean(actual_r[mask]))
            hit_rates.append(hr)
            mean_r_by_decile.append(mr)
        else:
            hit_rates.append(np.nan)
            mean_r_by_decile.append(np.nan)
    
    x = np.arange(10)
    ax.bar(x, hit_rates, alpha=0.7, label='Hit Rate')
    ax.set_xlabel('Prediction Decile (0=lowest, 9=highest)')
    ax.set_ylabel('Hit Rate')
    ax.set_title('Hit Rate by Prediction Decile')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 9. Mean R by Prediction Decile
    ax = fig.add_subplot(gs[2, 2])
    ax.bar(x, mean_r_by_decile, alpha=0.7, color='orange')
    ax.axhline(0, color='r', linestyle='--', linewidth=1)
    ax.set_xlabel('Prediction Decile (0=lowest, 9=highest)')
    ax.set_ylabel('Mean Realized R')
    ax.set_title('Mean R by Prediction Decile')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 10. Prediction Uncertainty (if available)
    if has_uncertainty:
        ax = fig.add_subplot(gs[3, 0])
        ax.scatter(pred_r, pred_std, alpha=0.3, s=10)
        ax.set_xlabel('Predicted E[R]')
        ax.set_ylabel('Prediction Std Dev (transformed space)')
        ax.set_title('Prediction Uncertainty')
        ax.grid(True, alpha=0.3)
        
        # Uncertainty vs Error
        ax = fig.add_subplot(gs[3, 1])
        errors = np.abs(actual_r - pred_r)
        ax.scatter(pred_std, errors, alpha=0.3, s=10)
        ax.set_xlabel('Prediction Std Dev')
        ax.set_ylabel('Absolute Error')
        ax.set_title('Uncertainty vs Error')
        ax.grid(True, alpha=0.3)
        
        # High uncertainty trades
        ax = fig.add_subplot(gs[3, 2])
        high_uncertainty = pred_std > np.percentile(pred_std, 75)
        low_uncertainty = pred_std <= np.percentile(pred_std, 75)
        
        mean_r_high = actual_r[high_uncertainty].mean()
        mean_r_low = actual_r[low_uncertainty].mean()
        
        ax.bar(['Low Uncertainty\n(bottom 75%)', 'High Uncertainty\n(top 25%)'],
               [mean_r_low, mean_r_high], alpha=0.7)
        ax.axhline(0, color='r', linestyle='--')
        ax.set_ylabel('Mean Realized R')
        ax.set_title('Performance by Uncertainty Level')
        ax.grid(True, alpha=0.3, axis='y')
    
    # Save
    plot_path = os.path.join(MODEL_DIR, f"evaluation_diagnostics_{TEST_START}_{TEST_END}.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n   ✅ Plots saved: {plot_path}")

# =============================================================================
# MAIN EVALUATION
# =============================================================================

def main():
    """Execute full evaluation pipeline."""
    print(f"\n{'='*70}")
    print("🚀 REGRESSION MODEL EVALUATION PIPELINE (FIXED)")
    print(f"{'='*70}")
    print(f"   Instrument: {INSTRUMENT} {DIRECTION}")
    print(f"   Test Period: {TEST_START} to {TEST_END}")
    
    # Load model
    model_data = load_model_and_metadata()
    models = model_data["models"]
    metadata = model_data["metadata"]
    feature_cols = model_data["feature_cols"]
    cat_feats = model_data["cat_feats"]
    imputation_config = model_data["imputation_config"]
    
    # Load test data
    test_df = load_test_data()
    
    # Prepare features
    print(f"\n{'='*70}")
    print("🔧 PREPARING TEST FEATURES")
    print(f"{'='*70}")
    
    X_test = test_df[feature_cols].copy()
    X_test = apply_imputation(X_test, imputation_config, cat_feats)
    
    print(f"   Features prepared: {len(feature_cols)}")
    
    # Generate predictions
    print(f"\n{'='*70}")
    print("🎯 GENERATING PREDICTIONS")
    print(f"{'='*70}")
    
    pred_r, pred_std = predict_ensemble(models, X_test)
    actual_r = test_df[REALIZED_R_COL].to_numpy()
    
    print(f"   Predictions generated: {len(pred_r):,}")
    if pred_std is not None:
        print(f"   Prediction uncertainty available: Yes")
        print(f"   Mean uncertainty (std): {np.mean(pred_std):.4f}")
    
    # Basic metrics
    print(f"\n{'='*70}")
    print("📊 PREDICTION QUALITY METRICS")
    print(f"{'='*70}")
    
    rmse = np.sqrt(mean_squared_error(actual_r, pred_r))
    mae = mean_absolute_error(actual_r, pred_r)
    corr = np.corrcoef(pred_r, actual_r)[0, 1]
    
    mean_pred = np.mean(pred_r)
    mean_actual = np.mean(actual_r)
    bias = mean_pred - mean_actual
    
    print(f"   RMSE: {rmse:.3f}R")
    print(f"   MAE: {mae:.3f}R")
    print(f"   Correlation: {corr:.4f} (r² = {corr**2:.4f})")
    print(f"   Mean Predicted E[R]: {mean_pred:+.3f}R")
    print(f"   Mean Actual E[R]: {mean_actual:+.3f}R")
    print(f"   Prediction Bias: {bias:+.3f}R ({abs(bias)/abs(mean_actual)*100:.1f}%)")
    
    if abs(bias) > 0.1:
        print(f"   ⚠️  WARNING: Bias > 0.1R - model calibration issue")
    
    # Threshold sweep
    print(f"\n{'='*70}")
    print("🔍 THRESHOLD ANALYSIS")
    print(f"{'='*70}")
    
    sweep_df = compute_threshold_sweep(pred_r, actual_r, test_df["Timestamp"])
    
    print(f"   Valid thresholds evaluated: {len(sweep_df)}")
    
    if len(sweep_df) > 0:
        print(f"\n   Top 5 Thresholds (by Adjusted Sharpe):")
        print(f"   {'Threshold':>10} {'Trades':>8} {'TPD':>6} {'E[R]':>8} {'Sharpe':>8} {'Hit%':>6}")
        print(f"   {'-'*60}")
        for idx, row in sweep_df.head(5).iterrows():
            print(f"   {row['threshold']:10.3f} {row['n_trades']:8,} "
                  f"{row['trades_per_day']:6.2f} {row['mean_actual_r']:+8.3f} "
                  f"{row['sharpe']:8.3f} {row['hit_rate']*100:6.1f}")
        
        # Save sweep results
        sweep_path = os.path.join(MODEL_DIR, f"threshold_sweep_{TEST_START}_{TEST_END}.csv")
        sweep_df.to_csv(sweep_path, index=False)
        print(f"\n   Saved: threshold_sweep_{TEST_START}_{TEST_END}.csv")
    
    # Select production threshold
    selected = select_production_threshold(sweep_df)
    
    if selected["status"] == "OK":
        print(f"\n{'='*70}")
        print("🎯 RECOMMENDED PRODUCTION THRESHOLD")
        print(f"{'='*70}")
        print(f"   Threshold: {selected['threshold']:+.3f}R (predicted E[R])")
        print(f"   Expected trades: {selected['n_trades']:,}")
        print(f"   Trades per day: {selected['trades_per_day']:.2f}")
        print(f"   Expected E[R]: {selected['expected_r']:+.3f}R")
        print(f"   Sharpe ratio: {selected['sharpe']:.3f}")
        print(f"   Adjusted Sharpe: {selected['sharpe_adjusted']:.3f}")
        print(f"   Hit rate: {selected['hit_rate']*100:.1f}%")
        
        # Deployment readiness check
        if selected['hit_rate'] > 0.90:
            print(f"   ⚠️  WARNING: Hit rate > 90% - likely overfit, use with caution")
        if selected['n_trades'] < 200:
            print(f"   ⚠️  WARNING: Only {selected['n_trades']} trades - small sample size")
    elif selected["status"] == "INSUFFICIENT_TRADES":
        print(f"\n   ⚠️  {selected.get('message', 'Could not determine valid production threshold')}")
    else:
        print(f"\n   ⚠️  Could not determine valid production threshold")
    
    # Tail performance analysis
    print(f"\n{'='*70}")
    print("📈 TAIL PERFORMANCE ANALYSIS")
    print(f"{'='*70}")
    
    # Top decile
    top_decile_mask = (pred_r >= np.percentile(pred_r, 90))
    top_decile_actual = actual_r[top_decile_mask]
    
    print(f"   Top Decile (top 10% predictions):")
    print(f"      Trades: {top_decile_mask.sum():,}")
    print(f"      Mean R: {top_decile_actual.mean():+.3f}R")
    print(f"      Hit rate: {(top_decile_actual > 0).mean()*100:.1f}%")
    print(f"      % R >= 1: {(top_decile_actual >= 1.0).mean()*100:.1f}%")
    print(f"      % R >= 2: {(top_decile_actual >= 2.0).mean()*100:.1f}%")
    
    # Bottom decile
    bottom_decile_mask = (pred_r <= np.percentile(pred_r, 10))
    bottom_decile_actual = actual_r[bottom_decile_mask]
    
    print(f"\n   Bottom Decile (bottom 10% predictions):")
    print(f"      Trades: {bottom_decile_mask.sum():,}")
    print(f"      Mean R: {bottom_decile_actual.mean():+.3f}R")
    print(f"      Hit rate: {(bottom_decile_actual > 0).mean()*100:.1f}%")
    
    # Calculate spread
    spread = top_decile_actual.mean() - bottom_decile_actual.mean()
    print(f"\n   Decile Spread (top - bottom): {spread:+.3f}R")
    
    if spread < 0.5:
        print(f"   ⚠️  WARNING: Weak decile separation - model has limited discrimination")
    elif spread > 1.0:
        print(f"   ✅ Good decile separation - model shows strong signal")
    
    # Prediction uncertainty analysis (if available)
    if pred_std is not None:
        print(f"\n{'='*70}")
        print("🔬 PREDICTION UNCERTAINTY ANALYSIS")
        print(f"{'='*70}")
        
        # Split by uncertainty quartiles
        q75 = np.percentile(pred_std, 75)
        high_unc_mask = (pred_std > q75)
        low_unc_mask = (pred_std <= q75)
        
        high_unc_actual = actual_r[high_unc_mask]
        low_unc_actual = actual_r[low_unc_mask]
        
        print(f"   High Uncertainty (top 25%):")
        print(f"      Trades: {high_unc_mask.sum():,}")
        print(f"      Mean R: {high_unc_actual.mean():+.3f}R")
        print(f"      Hit rate: {(high_unc_actual > 0).mean()*100:.1f}%")
        
        print(f"\n   Low Uncertainty (bottom 75%):")
        print(f"      Trades: {low_unc_mask.sum():,}")
        print(f"      Mean R: {low_unc_actual.mean():+.3f}R")
        print(f"      Hit rate: {(low_unc_actual > 0).mean()*100:.1f}%")
        
        # Check if uncertainty is informative
        if low_unc_actual.mean() > high_unc_actual.mean():
            print(f"\n   ✅ Uncertainty is informative - filter high uncertainty trades")
        else:
            print(f"\n   ⚠️  Uncertainty not informative - bag variance not useful")
    
    # Generate plots
    print(f"\n{'='*70}")
    print("📊 GENERATING DIAGNOSTIC PLOTS")
    print(f"{'='*70}")
    
    create_diagnostic_plots(pred_r, actual_r, sweep_df, selected, pred_std)
    
    # Save evaluation summary
    eval_summary = {
        "test_period": f"{TEST_START} to {TEST_END}",
        "test_samples": int(len(test_df)),
        "model_type": metadata.get("model_type", "Unknown"),
        "transform_type": metadata.get("transform_type", "legacy"),
        "embargo_days": metadata.get("embargo_days", 0),
        "metrics": {
            "rmse": float(rmse),
            "mae": float(mae),
            "correlation": float(corr),
            "r_squared": float(corr**2),
            "mean_predicted_r": float(mean_pred),
            "mean_actual_r": float(mean_actual),
            "prediction_bias": float(bias),
            "bias_pct": float(abs(bias)/abs(mean_actual)*100) if mean_actual != 0 else None,
        },
        "recommended_threshold": selected,
        "tail_performance": {
            "top_decile_mean_r": float(top_decile_actual.mean()),
            "top_decile_hit_rate": float((top_decile_actual > 0).mean()),
            "bottom_decile_mean_r": float(bottom_decile_actual.mean()),
            "decile_spread": float(spread),
        },
    }
    
    if pred_std is not None:
        eval_summary["uncertainty_analysis"] = {
            "mean_uncertainty": float(np.mean(pred_std)),
            "high_unc_mean_r": float(high_unc_actual.mean()),
            "low_unc_mean_r": float(low_unc_actual.mean()),
            "uncertainty_informative": bool(low_unc_actual.mean() > high_unc_actual.mean()),
        }
    
    summary_path = os.path.join(MODEL_DIR, f"evaluation_summary_{TEST_START}_{TEST_END}.json")
    with open(summary_path, "w") as f:
        json.dump(eval_summary, f, indent=2)
    
    print(f"\n   Saved: evaluation_summary_{TEST_START}_{TEST_END}.json")
    
    # Final deployment recommendation
    print(f"\n{'='*70}")
    print("🎯 DEPLOYMENT RECOMMENDATION")
    print(f"{'='*70}")
    
    # Scoring criteria
    score = 0
    max_score = 5
    issues = []
    
    # 1. Correlation check
    if corr >= 0.30:
        score += 1
        print(f"   ✅ Correlation: {corr:.3f} (>= 0.30)")
    elif corr >= 0.25:
        score += 0.5
        print(f"   ⚠️  Correlation: {corr:.3f} (marginal, target >= 0.30)")
        issues.append("Weak correlation")
    else:
        print(f"   ❌ Correlation: {corr:.3f} (< 0.25, insufficient)")
        issues.append("Insufficient correlation")
    
    # 2. Bias check
    if abs(bias) <= 0.1:
        score += 1
        print(f"   ✅ Bias: {bias:+.3f}R (<= 0.1R)")
    elif abs(bias) <= 0.15:
        score += 0.5
        print(f"   ⚠️  Bias: {bias:+.3f}R (acceptable, but monitor)")
        issues.append("Moderate bias")
    else:
        print(f"   ❌ Bias: {bias:+.3f}R (> 0.15R, requires fix)")
        issues.append("Excessive bias")
    
    # 3. Decile spread check
    if spread >= 1.0:
        score += 1
        print(f"   ✅ Decile spread: {spread:+.3f}R (>= 1.0R)")
    elif spread >= 0.7:
        score += 0.5
        print(f"   ⚠️  Decile spread: {spread:+.3f}R (marginal)")
        issues.append("Weak tail separation")
    else:
        print(f"   ❌ Decile spread: {spread:+.3f}R (< 0.7R, weak signal)")
        issues.append("Insufficient tail separation")
    
    # 4. Threshold quality check
    if selected["status"] == "OK":
        if selected["hit_rate"] <= 0.85 and selected["n_trades"] >= 200:
            score += 1
            print(f"   ✅ Threshold: Realistic hit rate ({selected['hit_rate']*100:.1f}%), sufficient trades ({selected['n_trades']})")
        elif selected["hit_rate"] > 0.90:
            print(f"   ❌ Threshold: Suspicious hit rate ({selected['hit_rate']*100:.1f}% > 90%)")
            issues.append("Overfit threshold")
        elif selected["n_trades"] < 200:
            score += 0.5
            print(f"   ⚠️  Threshold: Small sample size ({selected['n_trades']} trades)")
            issues.append("Small threshold sample")
        else:
            score += 0.5
            print(f"   ⚠️  Threshold: Marginal quality")
    else:
        print(f"   ❌ Threshold: No valid threshold found")
        issues.append("No valid threshold")
    
    # 5. Expected return check
    if selected["status"] == "OK" and selected["expected_r"] >= 0.6:
        score += 1
        print(f"   ✅ Expected R: {selected['expected_r']:+.3f}R (>= 0.6R)")
    elif selected["status"] == "OK" and selected["expected_r"] >= 0.4:
        score += 0.5
        print(f"   ⚠️  Expected R: {selected['expected_r']:+.3f}R (marginal)")
    else:
        exp_r = selected.get("expected_r", 0)
        print(f"   ❌ Expected R: {exp_r:+.3f}R (< 0.4R)")
        issues.append("Low expected return")
    
    print(f"\n   Final Score: {score}/{max_score}")
    
    # Recommendation
    if score >= 4.0:
        print(f"\n   ✅ DEPLOY: Model meets production criteria")
        print(f"      Suggested position size: 100% (standard)")
    elif score >= 3.0:
        print(f"\n   ⚠️  CONDITIONAL DEPLOY: Model is borderline")
        print(f"      Suggested position size: 50% (reduced risk)")
        print(f"      Issues to monitor: {', '.join(issues)}")
    elif score >= 2.0:
        print(f"\n   ⚠️  PAPER TRADE: Model shows promise but needs validation")
        print(f"      Run forward test for 1-2 months before live deployment")
        print(f"      Issues: {', '.join(issues)}")
    else:
        print(f"\n   ❌ REJECT: Model not ready for deployment")
        print(f"      Critical issues: {', '.join(issues)}")
        print(f"      Recommended actions:")
        if corr < 0.25:
            print(f"         - Feature engineering (add regime features, volatility clustering)")
        if abs(bias) > 0.15:
            print(f"         - Re-check transform calibration")
        if spread < 0.7:
            print(f"         - Investigate sample weighting effectiveness")
    
    print(f"\n{'='*70}")
    print("✅ EVALUATION COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()