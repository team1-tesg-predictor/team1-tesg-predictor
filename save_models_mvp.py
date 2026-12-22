"""
save_models_mvp.py — TAIWAN ESG INTELLIGENCE (Phase 3 Website MVP)
------------------------------------------------------------------
Trains the 12 industry-specific Random Forest models (4 industries x 3 ESG pillars)
using the cleaned TEJ dataset (cleaned_esg_all4.csv) and exports:
  1. Compact compressed Random Forest bundles (.joblib) in models/
  2. Aggregate-only market statistics, quantiles, out-of-sample metrics,
     temporal split robustness checks, multicollinearity pairs, and
     out-of-sample TreeSHAP Mean |SHAP| matrices in models/metadata.json

STRICT DATA GOVERNANCE (NTPU / TEJ Compliance):
  - ZERO raw firm-level records, company IDs (COID), or company names are exported.
  - Only trained model objects and aggregate statistical summaries are saved.
  - Preprocessing (1%-99% Winsorization + MinMaxScaler) is fit STRICTLY on each
    training set to prevent data leakage.

Usage:
    python save_models_mvp.py
    python save_models_mvp.py "C:/path/to/cleaned_esg_all4.csv"
"""

import os
import sys
import json
import datetime
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# ------------------------------------------------------------------------------
# CONFIGURATION (Matches ESG_Machine_learning_RF.py exactly)
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "models")
RANDOM_STATE = 42
SHAP_SAMPLE_MAX = 400      # Out-of-sample test subset size for TreeSHAP summary
TEMPORAL_TRAIN_END = 2022  # Robustness check: Train <= 2022, Test >= 2023

POSSIBLE_CSV_PATHS = [
    os.path.join(BASE_DIR, "cleaned_esg_all4.csv"),
    os.path.join(BASE_DIR, "ESG_RF", "cleaned_esg_all4.csv"),
    os.path.join(BASE_DIR, "ESG_25", "cleaned_esg_all4.csv"),
    os.path.join(os.path.dirname(BASE_DIR), "cleaned_esg_all4.csv"),
    os.path.join(os.path.dirname(BASE_DIR), "ESG_RF", "cleaned_esg_all4.csv"),
    os.path.join(os.getcwd(), "cleaned_esg_all4.csv"),
    os.path.join(os.getcwd(), "ESG_RF", "cleaned_esg_all4.csv"),
    "cleaned_esg_all4.csv",
]

PILLAR_COLS = [
    "Environment Score",
    "Social Score",
    "Governance Score",
]

FEATURE_COLS = [
    # Core Financial Indicators (13)
    "ROA",
    "Gross_Margin",
    "Book_Value_Per_Share",
    "Sales_Per_Share",
    "Recurring_EPS",
    "Dividend_Yield",
    "Tobins_Q",
    "Current_Ratio",
    "Debt_to_Assets",
    "Debt_to_Equity",
    "LT_Cap_to_Fixed_Assets",
    "Total_Asset_Turnover",
    "Cash_Flow_Adequacy_Ratio",
    # Size & Human Capital (5)
    "Log_Total_Assets",
    "Log_Employees",
    "Master_PhD_Pct",
    "Average_Seniority",
    "Average_Age",
    # Board & Corporate Governance (7)
    "Board_Seats",
    "Num_Supervisors",
    "Board_Ownership_Pct",
    "Main_Shareholders_Pct",
    "Board_Pledged_Pct",
    "Dir_Liability_Ins",
    "Indep_Interlocking",
]

BINARY_COLS = {"Dir_Liability_Ins", "Indep_Interlocking"}

INDUSTRIES = [
    "Traditional Manufacturing & Others",
    "Electronic & IT",
    "Biotechnology & Healthcare",
    "Financial Services",
]


def find_cleaned_csv(cli_arg=None):
    if cli_arg:
        if os.path.exists(cli_arg):
            return cli_arg
        raise FileNotFoundError(f"Specified CSV path does not exist: {cli_arg}")
    for path in POSSIBLE_CSV_PATHS:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Could not locate 'cleaned_esg_all4.csv'. Place it in the same folder as "
        "save_models_mvp.py, or run: python save_models_mvp.py \"C:/path/to/cleaned_esg_all4.csv\""
    )


def fit_winsor_bounds(df_train, cols):
    """Compute 1st-99th percentile bounds strictly on training fold (continuous vars only)."""
    bounds = {}
    for col in cols:
        if col in BINARY_COLS:
            bounds[col] = (0.0, 1.0)
        else:
            lo = float(np.nanpercentile(df_train[col], 1))
            hi = float(np.nanpercentile(df_train[col], 99))
            bounds[col] = (lo, hi)
    return bounds


def apply_winsor_bounds(df_in, cols, bounds):
    df_out = df_in[cols].copy()
    for col in cols:
        lo, hi = bounds[col]
        df_out[col] = np.clip(df_out[col].astype(float), lo, hi)
    return df_out


def compute_mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > 1e-8
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def compute_quantiles_dict(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return {
        "mean": round(float(np.mean(arr)), 2),
        "std": round(float(np.std(arr)), 2),
        "p05": round(float(np.percentile(arr, 5)), 2),
        "p10": round(float(np.percentile(arr, 10)), 2),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "median": round(float(np.percentile(arr, 50)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "quantiles": [round(float(np.percentile(arr, q)), 2) for q in range(0, 101)],
    }


def make_rf_params(industry):
    if industry == "Financial Services":
        return dict(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    return dict(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def get_applicability_tier(n_obs, n_features, avg_r2_test):
    if n_obs < 1000 or n_features < 25:
        return {
            "level": "Exploratory",
            "label": "Limited Sample / Exploratory",
            "note": (
                "Smaller sample size and/or fewer applicable accounting ratios. "
                "Interpret outputs cautiously alongside domain judgment."
            ),
        }
    if n_obs < 3000 or avg_r2_test < 0.35:
        return {
            "level": "Moderate",
            "label": "Moderate Sample Coverage",
            "note": (
                "Moderate sector coverage; firm-level dispersion remains meaningful. "
                "Always review uncertainty bands and OOD alerts."
            ),
        }
    return {
        "level": "Broad",
        "label": "Broad Sector Coverage",
        "note": (
            "Large sector sample with all 25 lagged indicators active. "
            "Still subject to non-causal interpretation and out-of-range caveats."
        ),
    }


def main():
    cli_path = sys.argv[1] if len(sys.argv) > 1 else None
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_path = find_cleaned_csv(cli_path)
    print(f"[INFO] Loading dataset from: {csv_path}")

    df = pd.read_csv(csv_path, dtype={"COID": str})
    missing_targets = [c for c in PILLAR_COLS if c not in df.columns]
    if missing_targets:
        raise ValueError(f"Missing target columns in CSV: {missing_targets}")

    has_year = "ESG_Year" in df.columns
    if has_year:
        df["ESG_Year"] = pd.to_numeric(df["ESG_Year"], errors="coerce")
        valid_years = df["ESG_Year"].dropna()
        if len(valid_years) > 0:
            year_min, year_max = int(valid_years.min()), int(valid_years.max())
        else:
            has_year = False
            year_min, year_max = None, None
    else:
        year_min, year_max = None, None

    initial_pool_n = int(len(df))
    active_frames_for_overview = []

    metadata = {
        "app_name": "TAIWAN ESG INTELLIGENCE",
        "phase": "Phase 3 — Website MVP",
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "random_state": RANDOM_STATE,
        "has_year": bool(has_year),
        "year_min": year_min,
        "year_max": year_max,
        "temporal_train_end": TEMPORAL_TRAIN_END,
        "shap_available_at_train": bool(HAS_SHAP),
        "initial_pool_n": initial_pool_n,
        "active_sector_n": 0,
        "pillars": PILLAR_COLS,
        "all_features": FEATURE_COLS,
        "binary_features": sorted(list(BINARY_COLS)),
        "market_overview": {},
        "industries": {},
    }

    for ind in INDUSTRIES:
        sub_raw = df[df["Industry_Group"] == ind].copy()
        if sub_raw.empty:
            print(f"[WARN] No observations found for industry: {ind}")
            continue

        # Retain indicators with >= 50% coverage (20/25 for Financial Services, 25/25 for others)
        valid_cols = [
            c for c in FEATURE_COLS
            if c in sub_raw.columns and sub_raw[c].notna().mean() >= 0.50
        ]
        sub_df = sub_raw.dropna(subset=valid_cols + PILLAR_COLS).copy()
        n_obs = len(sub_df)
        if n_obs < 50:
            print(f"[WARN] Skipping {ind}: only {n_obs} complete rows.")
            continue

        keep_overview_cols = ["Industry_Group"] + (["ESG_Year"] if has_year else []) + PILLAR_COLS
        active_frames_for_overview.append(sub_df[keep_overview_cols])
        print(f"\n[INDUSTRY] {ind} | n = {n_obs:,} | Active Features = {len(valid_cols)}/25")

        excluded_cols = [c for c in FEATURE_COLS if c not in valid_cols]
        rf_params = make_rf_params(ind)

        # Shared 80/20 pooled split per industry so E, S, G share identical hold-out set
        train_idx, test_idx = train_test_split(
            sub_df.index, test_size=0.20, random_state=RANDOM_STATE
        )
        df_train = sub_df.loc[train_idx]
        df_test = sub_df.loc[test_idx]

        # Leakage-free Winsorization + MinMaxScaler fit STRICTLY on training fold
        winsor_bounds = fit_winsor_bounds(df_train, valid_cols)
        X_train_w = apply_winsor_bounds(df_train, valid_cols, winsor_bounds)
        X_test_w = apply_winsor_bounds(df_test, valid_cols, winsor_bounds)

        scaler = MinMaxScaler()
        X_train_s = pd.DataFrame(
            scaler.fit_transform(X_train_w), columns=valid_cols, index=df_train.index
        )
        X_test_s = pd.DataFrame(
            scaler.transform(X_test_w), columns=valid_cols, index=df_test.index
        )

        # Aggregate feature distributions (training set only — ZERO raw rows exported)
        feature_stats = {}
        for col in valid_cols:
            vals = df_train[col].dropna().astype(float)
            if col in BINARY_COLS:
                pos_rate = float(vals.mean())
                feature_stats[col] = {
                    "is_binary": True,
                    "p05": 0.0, "p25": 0.0, "median": float(round(pos_rate)),
                    "p75": 1.0, "p95": 1.0, "min": 0.0, "max": 1.0,
                    "mean": round(pos_rate, 4),
                }
            else:
                feature_stats[col] = {
                    "is_binary": False,
                    "p05": round(float(np.percentile(vals, 5)), 4),
                    "p25": round(float(np.percentile(vals, 25)), 4),
                    "median": round(float(np.percentile(vals, 50)), 4),
                    "p75": round(float(np.percentile(vals, 75)), 4),
                    "p95": round(float(np.percentile(vals, 95)), 4),
                    "min": round(float(winsor_bounds[col][0]), 4),
                    "max": round(float(winsor_bounds[col][1]), 4),
                    "mean": round(float(vals.mean()), 4),
                }

        # Aggregate Top-25% & Bottom-25% quartile profiles (NO individual firms)
        avg_esg_train = df_train[PILLAR_COLS].mean(axis=1)
        top25_mask = avg_esg_train >= np.percentile(avg_esg_train, 75)
        bot25_mask = avg_esg_train <= np.percentile(avg_esg_train, 25)
        top25_profile = {}
        bot25_profile = {}
        for col in valid_cols:
            if col in BINARY_COLS:
                top25_profile[col] = int(round(df_train.loc[top25_mask, col].mean()))
                bot25_profile[col] = int(round(df_train.loc[bot25_mask, col].mean()))
            else:
                top25_profile[col] = round(float(df_train.loc[top25_mask, col].median()), 4)
                bot25_profile[col] = round(float(df_train.loc[bot25_mask, col].median()), 4)

        # Subset of test set for precomputed global TreeSHAP summary
        if len(X_test_s) > SHAP_SAMPLE_MAX:
            shap_sample_idx = X_test_s.sample(n=SHAP_SAMPLE_MAX, random_state=RANDOM_STATE).index
        else:
            shap_sample_idx = X_test_s.index
        X_shap_sample = X_test_s.loc[shap_sample_idx]
        X_shap_orig = X_test_w.loc[shap_sample_idx]

        # Optional temporal split robustness check (Train <= 2022 -> Test >= 2023)
        do_temporal = False
        if has_year:
            tr_t_mask = sub_df["ESG_Year"] <= TEMPORAL_TRAIN_END
            te_t_mask = sub_df["ESG_Year"] > TEMPORAL_TRAIN_END
            if tr_t_mask.sum() >= 100 and te_t_mask.sum() >= 30:
                do_temporal = True
                df_tr_t = sub_df.loc[tr_t_mask]
                df_te_t = sub_df.loc[te_t_mask]
                wb_t = fit_winsor_bounds(df_tr_t, valid_cols)
                X_tr_tw = apply_winsor_bounds(df_tr_t, valid_cols, wb_t)
                X_te_tw = apply_winsor_bounds(df_te_t, valid_cols, wb_t)
                sc_t = MinMaxScaler()
                X_tr_ts = pd.DataFrame(sc_t.fit_transform(X_tr_tw), columns=valid_cols)
                X_te_ts = pd.DataFrame(sc_t.transform(X_te_tw), columns=valid_cols)

        pillar_models = {}
        pillar_metrics = {}
        pillar_benchmarks = {}
        global_shap = {}
        temporal_metrics = {}

        for pillar in PILLAR_COLS:
            y_train = df_train[pillar].values.astype(float)
            y_test = df_test[pillar].values.astype(float)

            model = RandomForestRegressor(**rf_params)
            model.fit(X_train_s, y_train)

            y_pred_train = model.predict(X_train_s)
            y_pred_test = model.predict(X_test_s)

            r2_tr = float(r2_score(y_train, y_pred_train))
            r2_te = float(r2_score(y_test, y_pred_test))
            rmse_te = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))
            mae_te = float(mean_absolute_error(y_test, y_pred_test))
            mape_te = compute_mape(y_test, y_pred_test)

            # Out-of-sample residual quantiles for empirical 80% interval (P10-P90)
            residuals = y_test - y_pred_test
            res_p10 = float(np.percentile(residuals, 10))
            res_p90 = float(np.percentile(residuals, 90))

            pillar_models[pillar] = model
            pillar_metrics[pillar] = {
                "r2_train": round(r2_tr, 4),
                "r2_test": round(r2_te, 4),
                "overfit_gap": round(r2_tr - r2_te, 4),
                "rmse_test": round(rmse_te, 3),
                "mae_test": round(mae_te, 3),
                "mape_test": round(mape_te, 2),
                "resid_p10": round(res_p10, 2),
                "resid_p90": round(res_p90, 2),
                "n_train": int(len(df_train)),
                "n_test": int(len(df_test)),
            }
            pillar_benchmarks[pillar] = compute_quantiles_dict(sub_df[pillar].values)

            # Precompute global Mean |SHAP| + linear direction hint
            if HAS_SHAP:
                expl = shap.TreeExplainer(model)
                sv = expl.shap_values(X_shap_sample)
                if isinstance(sv, list):
                    sv = sv[0]
                sv = np.asarray(sv, dtype=float)
                mean_abs_shap = np.mean(np.abs(sv), axis=0)
                shap_list = []
                for j, col in enumerate(valid_cols):
                    xj = X_shap_orig[col].values.astype(float)
                    sj = sv[:, j]
                    if np.std(xj) > 1e-12 and np.std(sj) > 1e-12:
                        corr_dir = float(np.corrcoef(xj, sj)[0, 1])
                    else:
                        corr_dir = 0.0
                    shap_list.append({
                        "feature": col,
                        "mean_abs_shap": round(float(mean_abs_shap[j]), 4),
                        "direction_corr": round(corr_dir, 3),
                    })
                shap_list.sort(key=lambda d: d["mean_abs_shap"], reverse=True)
                global_shap[pillar] = {
                    "method": "Exact TreeSHAP (Out-of-Sample Test Set)",
                    "sample_n": int(len(X_shap_sample)),
                    "drivers": shap_list,
                }
            else:
                imp = model.feature_importances_
                shap_list = [
                    {"feature": col, "mean_abs_shap": round(float(imp[j]), 4), "direction_corr": 0.0}
                    for j, col in enumerate(valid_cols)
                ]
                shap_list.sort(key=lambda d: d["mean_abs_shap"], reverse=True)
                global_shap[pillar] = {
                    "method": "RF Impurity Importance (install 'shap' for TreeSHAP)",
                    "sample_n": int(len(df_train)),
                    "drivers": shap_list,
                }

            # Optional Temporal Split Robustness Check (Train <= 2022 -> Test >= 2023)
            if do_temporal:
                rf_t = RandomForestRegressor(**rf_params)
                rf_t.fit(X_tr_ts, df_tr_t[pillar].values.astype(float))
                yp_t = rf_t.predict(X_te_ts)
                yt_t = df_te_t[pillar].values.astype(float)
                temporal_metrics[pillar] = {
                    "r2_test": round(float(r2_score(yt_t, yp_t)), 4),
                    "rmse_test": round(float(np.sqrt(mean_squared_error(yt_t, yp_t))), 3),
                    "mae_test": round(float(mean_absolute_error(yt_t, yp_t)), 3),
                    "n_train": int(len(df_tr_t)),
                    "n_test": int(len(df_te_t)),
                }

            temp_str = (
                f" | Temporal R2={temporal_metrics[pillar]['r2_test']:.3f}"
                if pillar in temporal_metrics else ""
            )
            print(
                f"   - {pillar:18s} | Test R2={r2_te:.4f} (Gap={r2_tr-r2_te:.3f}) "
                f"| RMSE={rmse_te:.2f} | MAE={mae_te:.2f}{temp_str}"
            )

        # Yearly aggregate E, S, G medians (no raw firm rows)
        yearly_sector = []
        if has_year:
            for yr_val, grp in sub_df.dropna(subset=["ESG_Year"]).groupby("ESG_Year"):
                yearly_sector.append({
                    "year": int(yr_val),
                    "n_firms": int(len(grp)),
                    "env_mean": round(float(grp["Environment Score"].mean()), 2),
                    "soc_mean": round(float(grp["Social Score"].mean()), 2),
                    "gov_mean": round(float(grp["Governance Score"].mean()), 2),
                    "env_median": round(float(grp["Environment Score"].median()), 2),
                    "soc_median": round(float(grp["Social Score"].median()), 2),
                    "gov_median": round(float(grp["Governance Score"].median()), 2),
                })

        avg_r2_test = float(np.mean([pillar_metrics[p]["r2_test"] for p in PILLAR_COLS]))
        applicability = get_applicability_tier(n_obs, len(valid_cols), avg_r2_test)

        # Save compressed joblib model bundle
        slug = ind.lower().replace("&", "and").replace(" ", "_").replace("__", "_")
        bundle_file = f"rf_{slug}.joblib"
        bundle_path = os.path.join(OUTPUT_DIR, bundle_file)
        joblib.dump(
            {
                "industry": ind,
                "valid_cols": valid_cols,
                "winsor_bounds": winsor_bounds,
                "scaler": scaler,
                "models": pillar_models,
            },
            bundle_path,
            compress=3,
        )

        # Pairwise high-correlation pairs (training set only — multicollinearity disclosure)
        corr_mat = df_train[valid_cols].corr().abs()
        high_corr_pairs = []
        for i in range(len(valid_cols)):
            for j in range(i + 1, len(valid_cols)):
                r_val = float(corr_mat.iloc[i, j])
                if np.isfinite(r_val) and r_val >= 0.65:
                    high_corr_pairs.append({
                        "feat_a": valid_cols[i],
                        "feat_b": valid_cols[j],
                        "abs_corr": round(r_val, 2),
                    })
        high_corr_pairs.sort(key=lambda d: d["abs_corr"], reverse=True)

        metadata["industries"][ind] = {
            "bundle_file": bundle_file,
            "sample_size": int(n_obs),
            "n_features": int(len(valid_cols)),
            "valid_cols": valid_cols,
            "excluded_cols": excluded_cols,
            "rf_params": {k: v for k, v in rf_params.items() if k != "n_jobs"},
            "applicability": applicability,
            "feature_stats": feature_stats,
            "top25_profile": top25_profile,
            "bot25_profile": bot25_profile,
            "metrics": pillar_metrics,
            "temporal_metrics": temporal_metrics,
            "pillar_benchmarks": pillar_benchmarks,
            "global_shap": global_shap,
            "yearly_trends": yearly_sector,
            "high_corr_pairs": high_corr_pairs[:8],
        }

        size_mb = os.path.getsize(bundle_path) / (1024 * 1024)
        print(f"   [SAVED] {bundle_path} ({size_mb:.2f} MB)")

    # Aggregate Market Overview (ZERO raw firm records)
    if active_frames_for_overview:
        all_active = pd.concat(active_frames_for_overview, ignore_index=True)
        metadata["active_sector_n"] = int(len(all_active))
        overall_yearly = []
        if has_year:
            for yr_val, grp in all_active.dropna(subset=["ESG_Year"]).groupby("ESG_Year"):
                overall_yearly.append({
                    "year": int(yr_val),
                    "n_firms": int(len(grp)),
                    "env_mean": round(float(grp["Environment Score"].mean()), 2),
                    "soc_mean": round(float(grp["Social Score"].mean()), 2),
                    "gov_mean": round(float(grp["Governance Score"].mean()), 2),
                    "env_median": round(float(grp["Environment Score"].median()), 2),
                    "soc_median": round(float(grp["Social Score"].median()), 2),
                    "gov_median": round(float(grp["Governance Score"].median()), 2),
                })

        metadata["market_overview"] = {
            "pillar_summary": {p: compute_quantiles_dict(all_active[p].values) for p in PILLAR_COLS},
            "yearly_trends": overall_yearly,
            "sector_counts": {
                ind: metadata["industries"][ind]["sample_size"]
                for ind in metadata["industries"]
            },
        }

    meta_path = os.path.join(OUTPUT_DIR, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n[DONE] Saved models & aggregate-only metadata to: {OUTPUT_DIR}")
    print(f"       Active sector observations represented: {metadata['active_sector_n']:,}")
    print("       Raw firm-level records exported: 0 (NTPU / TEJ compliant)")
    print("Next step: run 'streamlit run app_mvp.py'")


if __name__ == "__main__":
    main()
