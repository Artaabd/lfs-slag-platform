import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from metallurgy_tools import LadleSlagMetallurgyEngine

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


# ==========================================
# 1. Project Paths
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def find_dataset(base_dir: Path, data_dir: Path) -> Path:
    """Automatically locate the main viscosity training dataset in data-raw, data/data-raw, data/raw, data/, or project root."""
    excluded_substrings = (
        "model_comparison",
        "feature_importance",
        "shap_importance",
        "sample_xrf",
        "external_validation",
        "shift_",
        "template",
    )
    search_roots = [
        base_dir / "data-raw",
        data_dir / "data-raw",
        data_dir / "raw",
        data_dir,
        base_dir,
    ]
    for root in search_roots:
        if not root.exists():
            continue
        candidates = [
            p
            for p in sorted(list(root.rglob("*.csv")) + list(root.rglob("*.xlsx")))
            if "reports" not in p.parts
            and not any(bad in p.name.lower() for bad in excluded_substrings)
        ]
        if candidates:
            vis_first = [p for p in candidates if "viscosity" in p.name.lower()]
            return vis_first[0] if vis_first else candidates[0]

    raise FileNotFoundError(
        f"No viscosity training CSV/XLSX dataset found in 'data-raw', '{data_dir}', or '{base_dir}'."
    )


def load_and_clean_data(file_path: Path) -> tuple[pd.DataFrame, list[str], str]:
    """Load, standardize column names, and clean the metallurgical slag dataset."""
    print(f"[INFO] Loading dataset: {file_path}")
    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    df.columns = [str(c).strip() for c in df.columns]

    rename_map = {}
    for col in df.columns:
        low = col.lower()
        if low == "gxjd":
            rename_map[col] = "OB"
        elif low in ["t", "temp", "temperature", "t(k)", "t(c)", "temp_c", "temp_k"]:
            rename_map[col] = "Temperature"
        elif low in ["vis", "viscosity", "viscosity(pa.s)", "eta", "viscosity_pas"]:
            rename_map[col] = "Viscosity"

    df = df.rename(columns=rename_map)

    if "Viscosity" not in df.columns:
        raise ValueError(
            f"Target column 'Viscosity' not found. Available columns: {list(df.columns)}"
        )

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    initial_rows = len(df)
    df = df.dropna(subset=["Viscosity"])
    df = df[df["Viscosity"] > 0]
    df = df.drop_duplicates().reset_index(drop=True)

    allowed_features = ["Temperature", "OB", "CaO", "Al2O3", "SiO2", "CaF2", "MgO", "FeO", "MnO"]
    feature_cols = [c for c in allowed_features if c in df.columns]
    df = df.dropna(thresh=max(1, int(len(feature_cols) * 0.5))).reset_index(drop=True)

    print(f"[INFO] Cleaned rows: {initial_rows} -> {len(df)} valid rows")
    print(f"[INFO] Selected features ({len(feature_cols)}): {feature_cols}")
    return df, feature_cols, "Viscosity"


def detect_units(df: pd.DataFrame) -> dict:
    """Detect temperature and composition units from dataset distributions."""
    temp_unit = "C"
    if "Temperature" in df.columns and df["Temperature"].median() > 1700:
        temp_unit = "K"

    oxide_cols = [c for c in ["CaO", "Al2O3", "SiO2", "CaF2", "MgO", "FeO", "MnO"] if c in df.columns]
    comp_unit = "wt_percent"
    if oxide_cols:
        median_sum = float(df[oxide_cols].fillna(0).sum(axis=1).median())
        if median_sum <= 1.5:
            comp_unit = "mole_or_mass_fraction"

    vis = df["Viscosity"].dropna()
    target_stats = {
        "min": round(float(vis.min()), 5),
        "p05": round(float(vis.quantile(0.05)), 5),
        "median": round(float(vis.median()), 5),
        "p95": round(float(vis.quantile(0.95)), 5),
        "max": round(float(vis.max()), 5),
    }

    return {
        "detected_temp_unit": temp_unit,
        "detected_comp_unit": comp_unit,
        "target_stats": target_stats,
    }


def build_composition_groups(
    df: pd.DataFrame, feature_cols: list[str], unit_info: dict
) -> pd.Series:
    """
    ساخت ستون شناسه گروه ترکیب شیمیایی (composition_group).
    پیش از ساخت شناسه، درصد اکسیدها تا ۱ رقم اعشار گرد می‌شوند (و اگر واحد خام کسر ۰–۱ باشد،
    ابتدا به مقیاس ۰–۱۰۰ تبدیل و سپس تا ۱ رقم اعشار گرد می‌شود) تا نشت دمایی یک ترکیب یکسان
    بین مجموعه آموزش و آزمون در GroupKFold رخ ندهد.
    """
    oxide_cols = [
        c for c in ["CaO", "Al2O3", "SiO2", "CaF2", "MgO", "FeO", "MnO"] if c in feature_cols
    ]
    if not oxide_cols:
        return pd.Series(np.arange(len(df)), index=df.index, name="composition_group")

    comp_unit = unit_info["detected_comp_unit"]
    rounded_cols = []
    for col in oxide_cols:
        vals = df[col].fillna(0.0).astype(float)
        pct_vals = (vals * 100.0).round(1) if comp_unit == "mole_or_mass_fraction" else vals.round(1)
        rounded_cols.append(pct_vals.map(lambda v: f"{col}:{v:.1f}"))

    group_keys = ["|".join(row) for row in zip(*rounded_cols)]
    return pd.Series(group_keys, index=df.index, name="composition_group")


def build_candidate_models(random_state: int = 42) -> dict:
    """Build regression pipelines with log-target transform for Arrhenius viscosity behavior."""
    base_models = {
        "Ridge (Baseline)": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=1.0)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("reg", RandomForestRegressor(n_estimators=300, random_state=random_state, n_jobs=-1)),
            ]
        ),
        "Extra Trees": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("reg", ExtraTreesRegressor(n_estimators=300, random_state=random_state, n_jobs=-1)),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "reg",
                    GradientBoostingRegressor(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=4,
                        subsample=0.85,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }

    if HAS_XGBOOST:
        base_models["XGBoost"] = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "reg",
                    XGBRegressor(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=4,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    return {
        name: TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)
        for name, pipe in base_models.items()
    }


def evaluate_predictions(y_true, y_pred) -> dict:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mae = float(mean_absolute_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p))
    mape = float(np.mean(np.abs((y_t - y_p) / np.clip(y_t, 1e-8, None))) * 100.0)
    return {
        "R2": round(r2, 4),
        "RMSE": round(rmse, 5),
        "MAE": round(mae, 5),
        "MAPE_%": round(mape, 2),
    }


def evaluate_cv_oof(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    splitter,
    groups: pd.Series | None = None,
) -> dict:
    """
    ارزیابی کامل Out-of-Fold با یک splitter مشخص (KFold یا GroupKFold).
    خروجی شامل R2، RMSE، MAPE کل OOF و میانگین/انحراف معیار R2 فولدهاست.
    """
    oof_preds = np.zeros(len(y), dtype=float)
    fold_r2s = []
    split_iter = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)

    for tr_idx, val_idx in split_iter:
        m = clone(model)
        m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        preds = np.asarray(m.predict(X.iloc[val_idx]), dtype=float)
        oof_preds[val_idx] = preds
        fold_r2s.append(float(r2_score(y.iloc[val_idx], preds)))

    agg = evaluate_predictions(y, oof_preds)
    return {
        "R2": agg["R2"],
        "RMSE": agg["RMSE"],
        "MAPE_%": agg["MAPE_%"],
        "Fold_R2_Mean": round(float(np.mean(fold_r2s)), 4),
        "Fold_R2_Std": round(float(np.std(fold_r2s)), 4),
    }


def evaluate_classical_benchmarks(
    X_full: pd.DataFrame,
    y_full: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    unit_info: dict,
) -> tuple[list[dict], dict]:
    """ارزیابی مدل‌های کلاسیک Urbain (1987) و Riboud (1981) روی مجموعه آزمون و کل دیتاست."""
    temp_unit = unit_info["detected_temp_unit"]
    comp_unit = unit_info["detected_comp_unit"]
    vis_scale = 10.0 if unit_info["target_stats"]["median"] > 1.5 else 1.0
    oxide_cols = [c for c in ["CaO", "Al2O3", "SiO2", "CaF2", "MgO", "FeO", "MnO"] if c in X_full.columns]
    engine = LadleSlagMetallurgyEngine()

    def _predict_df(X_in: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        u_list, r_list = [], []
        for _, row in X_in.iterrows():
            t_raw = float(row.get("Temperature", 1873.15))
            t_k = t_raw if temp_unit == "K" else (t_raw + 273.15)
            raw_ox = {ox: max(0.0, float(row[ox])) if pd.notna(row[ox]) else 0.0 for ox in oxide_cols}
            if comp_unit == "mole_or_mass_fraction":
                tot = sum(raw_ox.values())
                mole_frac = {k: (v / tot if tot > 0 else 0.0) for k, v in raw_ox.items()}
            else:
                mole_frac = engine.wt_to_mole_fractions(raw_ox)

            u_list.append(engine.calculate_urbain_viscosity_pas(mole_frac, t_k) * vis_scale)
            r_list.append(engine.calculate_riboud_viscosity_pas(mole_frac, t_k) * vis_scale)
        return np.asarray(u_list, dtype=float), np.asarray(r_list, dtype=float)

    u_test, r_test = _predict_df(X_test)
    u_full, r_full = _predict_df(X_full)

    u_test_m = evaluate_predictions(y_test, u_test)
    r_test_m = evaluate_predictions(y_test, r_test)
    u_full_m = evaluate_predictions(y_full, u_full)
    r_full_m = evaluate_predictions(y_full, r_full)

    rows = [
        {
            "Model": "Urbain (Classical 1987)",
            "Train_R2": np.nan,
            "CV_R2_Mean": np.nan,
            "CV_R2_Std": np.nan,
            "Test_R2": u_test_m["R2"],
            "RMSE": u_test_m["RMSE"],
            "MAE": u_test_m["MAE"],
            "MAPE_%": u_test_m["MAPE_%"],
            "KFold_5F_R2": u_full_m["R2"],
            "KFold_5F_RMSE": u_full_m["RMSE"],
            "KFold_5F_MAPE_%": u_full_m["MAPE_%"],
            "GroupKFold_5F_R2": u_full_m["R2"],
            "GroupKFold_5F_RMSE": u_full_m["RMSE"],
            "GroupKFold_5F_MAPE_%": u_full_m["MAPE_%"],
        },
        {
            "Model": "Riboud (Classical 1981)",
            "Train_R2": np.nan,
            "CV_R2_Mean": np.nan,
            "CV_R2_Std": np.nan,
            "Test_R2": r_test_m["R2"],
            "RMSE": r_test_m["RMSE"],
            "MAE": r_test_m["MAE"],
            "MAPE_%": r_test_m["MAPE_%"],
            "KFold_5F_R2": r_full_m["R2"],
            "KFold_5F_RMSE": r_full_m["RMSE"],
            "KFold_5F_MAPE_%": r_full_m["MAPE_%"],
            "GroupKFold_5F_R2": r_full_m["R2"],
            "GroupKFold_5F_RMSE": r_full_m["RMSE"],
            "GroupKFold_5F_MAPE_%": r_full_m["MAPE_%"],
        },
    ]
    summary = {
        "Urbain_1987": {"Test_R2": u_test_m["R2"], "RMSE": u_test_m["RMSE"], "MAE": u_test_m["MAE"], "MAPE_%": u_test_m["MAPE_%"]},
        "Riboud_1981": {"Test_R2": r_test_m["R2"], "RMSE": r_test_m["RMSE"], "MAE": r_test_m["MAE"], "MAPE_%": r_test_m["MAPE_%"]},
    }
    return rows, summary


def tune_gradient_boosting(X_train, y_train, random_state: int = 42):
    """Hyperparameter tuning strictly on training folds (no test leakage)."""
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", GradientBoostingRegressor(random_state=random_state)),
        ]
    )
    model = TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)

    param_dist = {
        "regressor__reg__n_estimators": [200, 300, 450, 600],
        "regressor__reg__learning_rate": [0.02, 0.05, 0.08, 0.1],
        "regressor__reg__max_depth": [3, 4, 5, 6],
        "regressor__reg__min_samples_split": [2, 4, 6],
        "regressor__reg__subsample": [0.75, 0.85, 1.0],
    }

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=25,
        cv=5,
        scoring="r2",
        random_state=random_state,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    clean_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
    return search.best_estimator_, clean_params


def calibrate_conformal_uncertainty(
    best_model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv,
    alpha: float = 0.10,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """کالیبراسیون عدم قطعیت به روش Out-of-Fold Conformal Prediction در فضای لگاریتمی ln(η)."""
    oof_preds = np.zeros(len(y_train), dtype=float)
    for tr_idx, val_idx in cv.split(X_train):
        fold_model = clone(best_model)
        fold_model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        oof_preds[val_idx] = np.asarray(
            fold_model.predict(X_train.iloc[val_idx]), dtype=float
        )

    y_train_arr = np.asarray(y_train, dtype=float)
    oof_preds = np.clip(oof_preds, 1e-8, None)

    ln_scores = np.abs(np.log(y_train_arr) - np.log(oof_preds))
    n_cal = len(ln_scores)
    q_level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal))
    q_hat_ln = float(np.quantile(ln_scores, q_level, method="higher"))

    test_preds = np.clip(np.asarray(best_model.predict(X_test), dtype=float), 1e-8, None)
    y_low = test_preds * np.exp(-q_hat_ln)
    y_high = test_preds * np.exp(q_hat_ln)
    y_true_arr = np.asarray(y_test, dtype=float)

    coverage = float(np.mean((y_true_arr >= y_low) & (y_true_arr <= y_high)) * 100.0)
    mean_width = float(np.mean(y_high - y_low))
    rel_width = float(np.mean((y_high - y_low) / np.clip(y_true_arr, 1e-8, None)) * 100.0)

    stats = {
        "method": "OOF Conformal Prediction (Log-Viscosity Space)",
        "nominal_confidence_%": round((1.0 - alpha) * 100.0, 1),
        "conformal_q_ln": round(q_hat_ln, 5),
        "multiplicative_low_factor": round(float(np.exp(-q_hat_ln)), 4),
        "multiplicative_high_factor": round(float(np.exp(q_hat_ln)), 4),
        "empirical_test_coverage_%": round(coverage, 2),
        "mean_interval_width_raw_unit": round(mean_width, 4),
        "mean_relative_width_%": round(rel_width, 2),
    }
    return stats, y_low, y_high


def save_shap_plots(model, X_full: pd.DataFrame, feature_cols: list[str], model_name: str) -> bool:
    """تولید نمودارهای SHAP (Summary Plot و Dependence Plot) برای تفسیرپذیری فیزیکی مدل."""
    if not HAS_SHAP:
        print("[WARN] Library 'shap' is not installed. Skipping SHAP plots.")
        return False

    try:
        pipe = model.regressor_
        imputer = pipe.named_steps["imputer"]
        reg_step = pipe.named_steps["reg"]

        X_imp = pd.DataFrame(imputer.transform(X_full), columns=feature_cols)
        explainer = shap.TreeExplainer(reg_step)
        shap_values = explainer.shap_values(X_imp)

        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        shap_df = pd.DataFrame(
            {"Feature": feature_cols, "Mean_Abs_SHAP_lnVis": np.round(mean_abs_shap, 5)}
        ).sort_values(by="Mean_Abs_SHAP_lnVis", ascending=False)
        shap_df.to_csv(REPORTS_DIR / "shap_importance.csv", index=False, encoding="utf-8-sig")

        plt.figure(figsize=(8.5, 5.5), dpi=300)
        shap.summary_plot(shap_values, X_imp, show=False)
        plt.title(f"SHAP Summary Plot (Impact on ln(Viscosity)) - {model_name}", fontsize=11)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "shap_summary_beeswarm.png", dpi=300, bbox_inches="tight")
        plt.close()

        priority_feats = ["OB", "SiO2", "CaO", "CaF2", "Temperature", "Al2O3", "MgO"]
        selected_feats = [f for f in priority_feats if f in feature_cols][:4]

        if selected_feats:
            fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), dpi=300)
            axes_flat = axes.ravel()
            for idx, feat in enumerate(selected_feats):
                shap.dependence_plot(feat, shap_values, X_imp, ax=axes_flat[idx], show=False)
                axes_flat[idx].set_title(f"SHAP Dependence: {feat}", fontsize=10.5)
                axes_flat[idx].grid(True, linestyle=":", alpha=0.5)
            for idx in range(len(selected_feats), 4):
                axes_flat[idx].axis("off")

            fig.suptitle(f"Physical Interpretability via SHAP Dependence - {model_name}", fontsize=12.5)
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.savefig(REPORTS_DIR / "shap_dependence_grid.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

        print("[INFO] SHAP plots and importance table generated successfully.")
        return True
    except Exception as exc:
        print(f"[WARN] Failed to generate SHAP plots: {exc}")
        return False


def save_thesis_plots(
    y_test,
    y_pred,
    y_low,
    y_high,
    model,
    feature_cols: list[str],
    model_name: str,
    coverage_pct: float,
):
    """Generate high-resolution (300 DPI) thesis-ready plots and tables."""
    y_test_arr = np.asarray(y_test, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    residuals = y_test_arr - y_pred_arr

    plt.figure(figsize=(7, 6), dpi=300)
    plt.scatter(y_test_arr, y_pred_arr, alpha=0.75, edgecolors="k", linewidths=0.5)
    min_val = min(float(y_test_arr.min()), float(y_pred_arr.min()))
    max_val = max(float(y_test_arr.max()), float(y_pred_arr.max()))
    plt.plot([min_val, max_val], [min_val, max_val], "r--", lw=1.8, label="Ideal (y = x)")
    plt.xlabel("Measured Viscosity")
    plt.ylabel("Predicted Viscosity")
    plt.title(f"Parity Plot - {model_name} (Test R2 = {r2_score(y_test_arr, y_pred_arr):.4f})")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "parity_plot.png", dpi=300)
    plt.close()

    plt.figure(figsize=(7.5, 5), dpi=300)
    plt.scatter(y_pred_arr, residuals, alpha=0.75, edgecolors="k", linewidths=0.5, color="#dd6b20")
    plt.axhline(0, color="r", linestyle="--", lw=1.5)
    plt.xlabel("Predicted Viscosity")
    plt.ylabel("Residual (Measured - Predicted)")
    plt.title(f"Residual Analysis - {model_name}")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "residual_plot.png", dpi=300)
    plt.close()

    order_idx = np.argsort(y_test_arr)
    x_idx = np.arange(len(y_test_arr))
    plt.figure(figsize=(8.5, 5), dpi=300)
    plt.fill_between(
        x_idx,
        y_low[order_idx],
        y_high[order_idx],
        color="#3b82f6",
        alpha=0.25,
        label=f"90% Conformal Interval (Empirical Coverage = {coverage_pct:.1f}%)",
    )
    plt.plot(x_idx, y_pred_arr[order_idx], color="#1d4ed8", lw=1.5, label="Predicted Viscosity")
    plt.scatter(x_idx, y_test_arr[order_idx], color="#111827", s=16, alpha=0.8, label="Measured Viscosity")
    plt.yscale("log")
    plt.xlabel("Test Samples (Sorted by Measured Viscosity)")
    plt.ylabel("Viscosity (Log Scale)")
    plt.title(f"Conformal Uncertainty Quantification - {model_name}")
    plt.legend(fontsize=8.5)
    plt.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "uncertainty_intervals.png", dpi=300)
    plt.close()

    reg_step = model.regressor_.named_steps.get("reg")
    if hasattr(reg_step, "feature_importances_"):
        importances = reg_step.feature_importances_
        imp_df = pd.DataFrame(
            {"Feature": feature_cols, "Importance": np.round(importances, 5)}
        ).sort_values(by="Importance", ascending=False)
        imp_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False, encoding="utf-8-sig")

        order = np.argsort(importances)
        plt.figure(figsize=(8, 5), dpi=300)
        plt.barh([feature_cols[i] for i in order], importances[order], color="#2b6cb0")
        plt.xlabel("Relative Feature Importance")
        plt.title(f"Feature Importance - {model_name}")
        plt.grid(axis="x", linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "feature_importance.png", dpi=300)
        plt.close()


def compute_domain_bounds(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    bounds = {}
    for col in feature_cols:
        series = df[col].dropna()
        bounds[col] = {
            "min": round(float(series.min()), 4),
            "p05": round(float(series.quantile(0.05)), 4),
            "p95": round(float(series.quantile(0.95)), 4),
            "max": round(float(series.max()), 4),
        }
    return bounds


def main():
    dataset_path = find_dataset(BASE_DIR, DATA_DIR)
    df, feature_cols, target_col = load_and_clean_data(dataset_path)
    unit_info = detect_units(df)

    # ساخت شناسه گروه ترکیب شیمیایی با گرد کردن درصد اکسیدها تا ۱ رقم اعشار
    df["composition_group"] = build_composition_groups(df, feature_cols, unit_info)
    n_unique_groups = int(df["composition_group"].nunique())
    n_group_splits = min(5, n_unique_groups)

    print(
        f"[INFO] Detected units -> Temp: {unit_info['detected_temp_unit']} | "
        f"Comp: {unit_info['detected_comp_unit']} | "
        f"Viscosity median: {unit_info['target_stats']['median']}"
    )
    print(
        f"[INFO] Unique chemical composition groups (rounded to 0.1 wt%/mol%): "
        f"{n_unique_groups} groups across {len(df)} rows -> {n_group_splits}-Fold GroupKFold"
    )

    X = df[feature_cols]
    y = df[target_col]
    groups = df["composition_group"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    gkf = GroupKFold(n_splits=n_group_splits)
    models = build_candidate_models(random_state=42)

    results = []
    trained_models = {}
    cv_detail_map = {}

    print("\n[INFO] Running 5-Fold KFold (Temp Interpolation) & 5-Fold GroupKFold (Unseen Compositions)...")
    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
        model.fit(X_train, y_train)
        train_r2 = float(r2_score(y_train, model.predict(X_train)))
        test_metrics = evaluate_predictions(y_test, model.predict(X_test))

        kf_oof = evaluate_cv_oof(model, X, y, cv, groups=None)
        gkf_oof = evaluate_cv_oof(model, X, y, gkf, groups=groups)

        row = {
            "Model": name,
            "Train_R2": round(train_r2, 4),
            "CV_R2_Mean": round(float(np.mean(cv_scores)), 4),
            "CV_R2_Std": round(float(np.std(cv_scores)), 4),
            "Test_R2": test_metrics["R2"],
            "RMSE": test_metrics["RMSE"],
            "MAE": test_metrics["MAE"],
            "MAPE_%": test_metrics["MAPE_%"],
            "KFold_5F_R2": kf_oof["R2"],
            "KFold_5F_RMSE": kf_oof["RMSE"],
            "KFold_5F_MAPE_%": kf_oof["MAPE_%"],
            "GroupKFold_5F_R2": gkf_oof["R2"],
            "GroupKFold_5F_RMSE": gkf_oof["RMSE"],
            "GroupKFold_5F_MAPE_%": gkf_oof["MAPE_%"],
        }
        results.append(row)
        trained_models[name] = model
        cv_detail_map[name] = {"kfold_5f": kf_oof, "group_kfold_5f": gkf_oof}

        print(
            f"  - {name:24s} | KFold R2: {kf_oof['R2']:.4f} (MAPE {kf_oof['MAPE_%']:5.2f}%) | "
            f"GroupKFold R2: {gkf_oof['R2']:.4f} (MAPE {gkf_oof['MAPE_%']:5.2f}%)"
        )

    print("\n[INFO] Tuning Gradient Boosting hyperparameters...")
    tuned_gb, best_params = tune_gradient_boosting(X_train, y_train, random_state=42)
    tuned_cv = cross_val_score(tuned_gb, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
    tuned_train_r2 = float(r2_score(y_train, tuned_gb.predict(X_train)))
    tuned_test_metrics = evaluate_predictions(y_test, tuned_gb.predict(X_test))
    tuned_kf_oof = evaluate_cv_oof(tuned_gb, X, y, cv, groups=None)
    tuned_gkf_oof = evaluate_cv_oof(tuned_gb, X, y, gkf, groups=groups)

    tuned_row = {
        "Model": "Gradient Boosting (Tuned)",
        "Train_R2": round(tuned_train_r2, 4),
        "CV_R2_Mean": round(float(np.mean(tuned_cv)), 4),
        "CV_R2_Std": round(float(np.std(tuned_cv)), 4),
        "Test_R2": tuned_test_metrics["R2"],
        "RMSE": tuned_test_metrics["RMSE"],
        "MAE": tuned_test_metrics["MAE"],
        "MAPE_%": tuned_test_metrics["MAPE_%"],
        "KFold_5F_R2": tuned_kf_oof["R2"],
        "KFold_5F_RMSE": tuned_kf_oof["RMSE"],
        "KFold_5F_MAPE_%": tuned_kf_oof["MAPE_%"],
        "GroupKFold_5F_R2": tuned_gkf_oof["R2"],
        "GroupKFold_5F_RMSE": tuned_gkf_oof["RMSE"],
        "GroupKFold_5F_MAPE_%": tuned_gkf_oof["MAPE_%"],
    }
    results.append(tuned_row)
    trained_models["Gradient Boosting (Tuned)"] = tuned_gb
    cv_detail_map["Gradient Boosting (Tuned)"] = {
        "kfold_5f": tuned_kf_oof,
        "group_kfold_5f": tuned_gkf_oof,
    }
    print(
        f"  - {'Gradient Boosting (Tuned)':24s} | KFold R2: {tuned_kf_oof['R2']:.4f} (MAPE {tuned_kf_oof['MAPE_%']:5.2f}%) | "
        f"GroupKFold R2: {tuned_gkf_oof['R2']:.4f} (MAPE {tuned_gkf_oof['MAPE_%']:5.2f}%)"
    )

    ml_results_df = pd.DataFrame(results).sort_values(by="CV_R2_Mean", ascending=False)
    best_model_name = ml_results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    best_preds = best_model.predict(X_test)
    best_test_eval = evaluate_predictions(y_test, best_preds)

    print("\n[INFO] Evaluating Classical Metallurgical Models (Urbain 1987 & Riboud 1981)...")
    classical_rows, classical_summary = evaluate_classical_benchmarks(
        X, y, X_test, y_test, unit_info
    )
    for c_row in classical_rows:
        print(
            f"  - {c_row['Model']:24s} | Test R2: {c_row['Test_R2']:.4f} | "
            f"Full-Set R2: {c_row['GroupKFold_5F_R2']:.4f} | MAPE: {c_row['MAPE_%']:.2f}%"
        )

    full_comparison_df = pd.concat([ml_results_df, pd.DataFrame(classical_rows)], ignore_index=True)
    full_comparison_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")

    print("\n[INFO] Calibrating OOF Conformal Prediction Intervals (90% CI in ln-viscosity space)...")
    uncertainty_stats, y_low, y_high = calibrate_conformal_uncertainty(
        best_model, X_train, y_train, X_test, y_test, cv=cv, alpha=0.10
    )
    print(
        f"  - Conformal q_ln: {uncertainty_stats['conformal_q_ln']} "
        f"(factors: [{uncertainty_stats['multiplicative_low_factor']}x, {uncertainty_stats['multiplicative_high_factor']}x])"
    )
    print(
        f"  - 90% Interval Empirical Test Coverage: {uncertainty_stats['empirical_test_coverage_%']}% | "
        f"Mean Relative Width: {uncertainty_stats['mean_relative_width_%']}%"
    )

    model_path = MODELS_DIR / "best_viscosity_model.pkl"
    joblib.dump(best_model, model_path)

    save_thesis_plots(
        y_test,
        best_preds,
        y_low,
        y_high,
        best_model,
        feature_cols,
        best_model_name,
        uncertainty_stats["empirical_test_coverage_%"],
    )
    shap_ok = save_shap_plots(best_model, X, feature_cols, best_model_name)

    best_cv_info = cv_detail_map[best_model_name]

    metadata = {
        "best_model_name": best_model_name,
        "selection_criterion": "5-Fold CV_R2_Mean",
        "dataset_file": dataset_path.name,
        "n_samples_total": int(len(df)),
        "n_unique_composition_groups": n_unique_groups,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "feature_columns": feature_cols,
        "target_column": target_col,
        "target_transform": "natural_log (ln)",
        **unit_info,
        "test_metrics": {
            "Test_R2": best_test_eval["R2"],
            "RMSE": best_test_eval["RMSE"],
            "MAE": best_test_eval["MAE"],
            "MAPE_%": best_test_eval["MAPE_%"],
        },
        "cv_comparison": {
            "grouping_rule": "Chemical oxide percentages rounded to 0.1% before grouping to prevent same-composition temperature leakage",
            "n_unique_composition_groups": n_unique_groups,
            "best_model_kfold_5f": best_cv_info["kfold_5f"],
            "best_model_group_kfold_5f": best_cv_info["group_kfold_5f"],
            "all_models": cv_detail_map,
        },
        "classical_benchmarks": classical_summary,
        "uncertainty_quantification": uncertainty_stats,
        "shap_generated": shap_ok,
        "tuned_gb_params": best_params,
        "domain_bounds": compute_domain_bounds(df, feature_cols),
    }

    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 75)
    print(f"BEST MODEL        : {best_model_name}")
    print(f"HOLDOUT TEST      : R2 = {best_test_eval['R2']} | RMSE = {best_test_eval['RMSE']} | MAPE = {best_test_eval['MAPE_%']}%")
    print(f"5-FOLD KFOLD      : R2 = {best_cv_info['kfold_5f']['R2']} | RMSE = {best_cv_info['kfold_5f']['RMSE']} | MAPE = {best_cv_info['kfold_5f']['MAPE_%']}%")
    print(f"5-FOLD GROUPKFOLD : R2 = {best_cv_info['group_kfold_5f']['R2']} | RMSE = {best_cv_info['group_kfold_5f']['RMSE']} | MAPE = {best_cv_info['group_kfold_5f']['MAPE_%']}% ({n_unique_groups} groups)")
    print(f"URBAIN / RIBOUD   : Urbain MAPE = {classical_summary['Urbain_1987']['MAPE_%']}% | Riboud MAPE = {classical_summary['Riboud_1981']['MAPE_%']}%")
    print(f"90% CONFORMAL CI  : Coverage = {uncertainty_stats['empirical_test_coverage_%']}% (q_ln = {uncertainty_stats['conformal_q_ln']})")
    print("=" * 75)


if __name__ == "__main__":
    main()