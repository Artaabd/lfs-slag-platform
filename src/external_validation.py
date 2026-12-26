import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_CSV = DATA_DIR / "external_validation_template.csv"

for p in (str(CURRENT_DIR), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.metallurgy_tools import LadleSlagMetallurgyEngine
except ImportError:
    from metallurgy_tools import LadleSlagMetallurgyEngine


OXIDE_COLS = ["CaO", "Al2O3", "SiO2", "MgO", "CaF2", "FeO", "MnO"]


def create_template_csv(path: Path) -> pd.DataFrame:
    """ایجاد فایل قالب استاندارد برای ثبت داده‌های آزمایشگاهی جدید (مقالات ۲۰۲۳ تا ۲۰۲۶)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    template_rows = [
        {
            "Sample_ID": "EXT-01",
            "Source_Ref": "Example_Template_2024_A",
            "CaO": 51.5,
            "Al2O3": 22.0,
            "SiO2": 14.5,
            "MgO": 8.0,
            "CaF2": 2.0,
            "FeO": 1.5,
            "MnO": 0.5,
            "Comp_Unit": "wt%",
            "Temperature_C": 1600.0,
            "Measured_Viscosity": 0.105,
            "Viscosity_Unit": "Pa.s",
        },
        {
            "Sample_ID": "EXT-02",
            "Source_Ref": "Example_Template_2024_B",
            "CaO": 48.0,
            "Al2O3": 16.0,
            "SiO2": 24.0,
            "MgO": 8.0,
            "CaF2": 2.0,
            "FeO": 1.5,
            "MnO": 0.5,
            "Comp_Unit": "wt%",
            "Temperature_C": 1580.0,
            "Measured_Viscosity": 0.230,
            "Viscosity_Unit": "Pa.s",
        },
        {
            "Sample_ID": "EXT-03",
            "Source_Ref": "Example_Template_2025_C",
            "CaO": 54.0,
            "Al2O3": 25.0,
            "SiO2": 10.0,
            "MgO": 7.0,
            "CaF2": 3.0,
            "FeO": 0.7,
            "MnO": 0.3,
            "Comp_Unit": "wt%",
            "Temperature_C": 1620.0,
            "Measured_Viscosity": 0.85,
            "Viscosity_Unit": "Poise",
        },
        {
            "Sample_ID": "EXT-04",
            "Source_Ref": "Example_Template_2025_D",
            "CaO": 44.0,
            "Al2O3": 14.0,
            "SiO2": 30.0,
            "MgO": 8.0,
            "CaF2": 2.0,
            "FeO": 1.5,
            "MnO": 0.5,
            "Comp_Unit": "wt%",
            "Temperature_C": 1550.0,
            "Measured_Viscosity": 0.420,
            "Viscosity_Unit": "Pa.s",
        },
        {
            "Sample_ID": "EXT-05",
            "Source_Ref": "Example_Template_2026_E",
            "CaO": 50.0,
            "Al2O3": 19.0,
            "SiO2": 18.0,
            "MgO": 9.0,
            "CaF2": 1.5,
            "FeO": 2.0,
            "MnO": 0.5,
            "Comp_Unit": "wt%",
            "Temperature_C": 1600.0,
            "Measured_Viscosity": 0.145,
            "Viscosity_Unit": "Pa.s",
        },
    ]
    df = pd.DataFrame(template_rows)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def mol_to_wt_percent(mol_comp: dict[str, float], engine: LadleSlagMetallurgyEngine) -> dict[str, float]:
    """تبدیل درصد مولی (mol%) به درصد وزنی (wt%) برای داده‌های مقالاتی که ترکیب را مولی گزارش کرده‌اند."""
    masses = {}
    for ox in OXIDE_COLS:
        m_val = max(0.0, float(mol_comp.get(ox, 0.0)))
        mw = engine.OXIDE_PROPERTIES[ox]["molar_mass"]
        masses[ox] = m_val * mw
    total_mass = sum(masses.values())
    if total_mass <= 0:
        return {ox: 0.0 for ox in OXIDE_COLS}
    return {ox: (m / total_mass) * 100.0 for ox, m in masses.items()}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """محاسبه معیارهای دقت در مقیاس خطی و لگاریتمی."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_t) & np.isfinite(y_p) & (y_t > 0) & (y_p > 0)
    y_t, y_p = y_t[mask], y_p[mask]
    if len(y_t) == 0:
        return {"N": 0, "R2": np.nan, "RMSE_Pas": np.nan, "MAE_Pas": np.nan, "MAPE_%": np.nan, "Log_RMSE": np.nan}

    r2 = r2_score(y_t, y_p) if len(y_t) >= 2 else np.nan
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mae = float(mean_absolute_error(y_t, y_p))
    mape = float(np.mean(np.abs((y_t - y_p) / y_t)) * 100.0)
    log_rmse = float(np.sqrt(mean_squared_error(np.log(y_t), np.log(y_p))))
    return {
        "N": int(len(y_t)),
        "R2": round(float(r2), 4) if np.isfinite(r2) else np.nan,
        "RMSE_Pas": round(rmse, 4),
        "MAE_Pas": round(mae, 4),
        "MAPE_%": round(mape, 2),
        "Log_RMSE": round(log_rmse, 4),
    }


def plot_external_parity(pred_df: pd.DataFrame, out_path: Path, model_name: str) -> None:
    """رسم نمودار Parity لگاریتمی برای مقایسه مدل ML (+ بازه Conformal ۹۰٪) در برابر Urbain و Riboud."""
    y_true = pred_df["Measured_Viscosity_Pas"].to_numpy(dtype=float)
    y_ml = pred_df["ML_Pred_Pas"].to_numpy(dtype=float)
    y_urb = pred_df["Urbain_Pred_Pas"].to_numpy(dtype=float)
    y_rib = pred_df["Riboud_Pred_Pas"].to_numpy(dtype=float)

    ci_lo = pred_df["ML_CI90_Low_Pas"].to_numpy(dtype=float)
    ci_hi = pred_df["ML_CI90_High_Pas"].to_numpy(dtype=float)
    in_dom = pred_df["In_Domain"].to_numpy(dtype=bool)

    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=300)

    vals_all = np.concatenate([y_true, y_ml, y_urb, y_rib])
    vals_all = vals_all[np.isfinite(vals_all) & (vals_all > 0)]
    vmin = max(1e-3, float(np.min(vals_all)) * 0.65)
    vmax = float(np.max(vals_all)) * 1.45

    grid = np.logspace(np.log10(vmin), np.log10(vmax), 100)
    ax.plot(grid, grid, color="#0f172a", lw=1.6, linestyle="-", label="Ideal (y = x)")
    ax.plot(grid, grid * 1.25, color="#64748b", lw=1.0, linestyle="--", label="±25% Error Band")
    ax.plot(grid, grid * 0.75, color="#64748b", lw=1.0, linestyle="--")

    # بازه اطمینان ۹۰٪ Conformal برای نقاط ML
    valid_ci = np.isfinite(ci_lo) & np.isfinite(ci_hi)
    if np.any(valid_ci):
        yerr_low = np.maximum(0.0, y_ml[valid_ci] - ci_lo[valid_ci])
        yerr_high = np.maximum(0.0, ci_hi[valid_ci] - y_ml[valid_ci])
        ax.errorbar(
            y_true[valid_ci],
            y_ml[valid_ci],
            yerr=[yerr_low, yerr_high],
            fmt="none",
            ecolor="#93c5fd",
            elinewidth=1.4,
            capsize=3,
            zorder=3,
            label="ML 90% Conformal CI",
        )

    ax.scatter(
        y_true[in_dom], y_ml[in_dom],
        s=68, color="#2563eb", edgecolor="white", lw=0.9, zorder=5,
        label=f"ML ({model_name}) - In-Domain",
    )
    if np.any(~in_dom):
        ax.scatter(
            y_true[~in_dom], y_ml[~in_dom],
            s=78, marker="D", color="#dc2626", edgecolor="white", lw=0.9, zorder=6,
            label=f"ML ({model_name}) - OOD",
        )

    ax.scatter(
        y_true, y_urb, s=46, marker="^", color="#16a34a", alpha=0.80, zorder=4, label="Urbain (1987)"
    )
    ax.scatter(
        y_true, y_rib, s=46, marker="s", color="#d97706", alpha=0.80, zorder=4, label="Riboud (1981)"
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_xlabel("Measured Viscosity (Pa.s)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Predicted Viscosity (Pa.s)", fontsize=11, fontweight="bold")
    ax.set_title("External Validation Parity Plot: ML vs. Urbain & Riboud", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.6)
    ax.legend(fontsize=8.5, frameon=True, loc="upper left")
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_external_validation(csv_path: Path) -> None:
    if not csv_path.exists():
        print(f"فایل ورودی یافت نشد؛ فایل قالب نمونه در مسیر زیر ساخته شد:\n  {csv_path}")
        create_template_csv(csv_path)

    df = pd.read_csv(csv_path)
    engine = LadleSlagMetallurgyEngine()
    model_name = engine.metadata.get("best_model_name", "Gradient Boosting")

    rows = []
    for idx, r in df.iterrows():
        sample_id = str(r.get("Sample_ID", f"EXT-{idx + 1:02d}"))
        source_ref = str(r.get("Source_Ref", "Unknown"))

        raw_comp = {ox: float(r.get(ox, 0.0)) if not pd.isna(r.get(ox, 0.0)) else 0.0 for ox in OXIDE_COLS}
        comp_unit = str(r.get("Comp_Unit", "wt%")).strip().lower()
        wt_comp = mol_to_wt_percent(raw_comp, engine) if "mol" in comp_unit else raw_comp

        temp_val = float(r.get("Temperature_C", r.get("Temperature", 1600.0)))
        if temp_val > 1800.0:
            temp_val -= 273.15

        vis_raw = float(r.get("Measured_Viscosity_Pas", r.get("Measured_Viscosity", np.nan)))
        vis_unit = str(r.get("Viscosity_Unit", "Pa.s")).strip().lower()
        vis_true_pas = vis_raw / 10.0 if "poise" in vis_unit or vis_unit == "p" else vis_raw

        ev = engine.evaluate_slag(**wt_comp, temperature=temp_val)
        ci_lo = ev.get("viscosity_ci_low_Pas")
        ci_hi = ev.get("viscosity_ci_high_Pas")
        covered = (
            bool(ci_lo <= vis_true_pas <= ci_hi)
            if (ci_lo is not None and ci_hi is not None and np.isfinite(vis_true_pas))
            else False
        )

        rows.append(
            {
                "Sample_ID": sample_id,
                "Source_Ref": source_ref,
                "Temperature_C": round(temp_val, 1),
                "Measured_Viscosity_Pas": round(vis_true_pas, 5),
                "ML_Pred_Pas": ev["predicted_viscosity_Pas"],
                "ML_CI90_Low_Pas": ci_lo,
                "ML_CI90_High_Pas": ci_hi,
                "CI90_Covered": covered,
                "Urbain_Pred_Pas": ev["urbain_viscosity_Pas"],
                "Riboud_Pred_Pas": ev["riboud_viscosity_Pas"],
                "In_Domain": ev["in_domain"],
                "OOD_Warnings_Count": len(ev["ood_warnings"]),
                "ML_Abs_Pct_Err_%": round(abs(ev["predicted_viscosity_Pas"] - vis_true_pas) / max(vis_true_pas, 1e-6) * 100.0, 2),
            }
        )

    pred_df = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pred_out = REPORTS_DIR / "external_validation_predictions.csv"
    metrics_out = REPORTS_DIR / "external_validation_metrics.csv"
    parity_out = REPORTS_DIR / "external_validation_parity.png"

    pred_df.to_csv(pred_out, index=False, encoding="utf-8-sig")

    summary_rows = []
    for subset_name, sub_df in [("All Samples", pred_df), ("In-Domain Only", pred_df[pred_df["In_Domain"]])]:
        if len(sub_df) == 0:
            continue
        cov_pct = round(float(sub_df["CI90_Covered"].mean() * 100.0), 1)
        for label, col in [
            (f"ML ({model_name})", "ML_Pred_Pas"),
            ("Urbain (1987)", "Urbain_Pred_Pas"),
            ("Riboud (1981)", "Riboud_Pred_Pas"),
        ]:
            m = compute_metrics(sub_df["Measured_Viscosity_Pas"].to_numpy(), sub_df[col].to_numpy())
            m["Subset"] = subset_name
            m["Model"] = label
            m["CI90_Coverage_%"] = cov_pct if label.startswith("ML") else np.nan
            summary_rows.append(m)

    metrics_df = pd.DataFrame(summary_rows)[
        ["Subset", "Model", "N", "R2", "RMSE_Pas", "MAE_Pas", "MAPE_%", "Log_RMSE", "CI90_Coverage_%"]
    ]
    metrics_df.to_csv(metrics_out, index=False, encoding="utf-8-sig")
    plot_external_parity(pred_df, parity_out, model_name)

    print("=" * 78)
    print(f"EXTERNAL VALIDATION REPORT | Input: {csv_path.name} ({len(pred_df)} samples)")
    print(f"In-Domain Samples: {int(pred_df['In_Domain'].sum())} / {len(pred_df)}")
    print("-" * 78)
    print(metrics_df.to_string(index=False))
    print("-" * 78)
    print(f"Saved Predictions : {pred_out}")
    print(f"Saved Metrics     : {metrics_out}")
    print(f"Saved Parity Plot : {parity_out}")
    print("=" * 78)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="External validation for LFS viscosity prediction model.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_CSV,
        help="Path to external validation CSV file.",
    )
    args = parser.parse_args()
    run_external_validation(args.input)