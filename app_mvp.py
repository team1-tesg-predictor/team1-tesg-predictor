"""
app_mvp.py — TAIWAN ESG INTELLIGENCE (Phase 3 — Website MVP)
------------------------------------------------------------
Understand. Predict. Benchmark. Improve.
The financial foundations of corporate sustainability.

Four MVP Core Features:
  1. Market Overview   — Aggregate ESG market & sector insights + model reliability matrix
  2. Company Profile   — Company-level E/S/G prediction with uncertainty bands & OOD alerts
  3. Peer Benchmark    — Competitor & sector-quartile comparison (zero raw TEJ rows exposed)
  4. AI Explanation    — Live company TreeSHAP + global out-of-sample Mean |SHAP| drivers

Five Governance Principles Built-In:
  1. Prediction != Causality (non-causal framing throughout)
  2. Out-of-Sample Sector Applicability (scope badges & Financial Services caveat)
  3. Point-in-Time / No Leakage (1-year lag t-1 -> t, train-only bounds, temporal check)
  4. Prediction Uncertainty (200-tree ensemble spread + test-set MAE/P10-P90 + OOD alerts)
  5. NTPU / TEJ Data Licensing Compliance (aggregate summaries & user inputs only)

Launch locally:
    streamlit run app_mvp.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# ------------------------------------------------------------------------------
# CONFIG & THEME
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

st.set_page_config(
    page_title="TAIWAN ESG INTELLIGENCE | Phase 3 MVP",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
    .stApp { background-color: #F7F9F5; }
    .hero-card {
        background: linear-gradient(125deg, #164A2E 0%, #1B5E3A 55%, #0D7A72 100%);
        padding: 1.35rem 1.75rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 0.85rem;
        box-shadow: 0 4px 14px rgba(22,74,46,0.12);
    }
    .hero-kicker {
        font-size: 0.72rem; font-weight: 600; letter-spacing: 1.4px;
        text-transform: uppercase; color: #A9DFBF; margin-bottom: 0.2rem;
    }
    .hero-title { font-size: 1.65rem; font-weight: 700; margin: 0; color: #FFFFFF; letter-spacing: 0.3px; }
    .hero-tagline { font-size: 0.94rem; font-weight: 500; color: #D9F2E1; margin: 0.2rem 0 0.35rem 0; }
    .hero-desc { font-size: 0.84rem; color: #E8F5ED; margin: 0; opacity: 0.95; }

    .gov-strip {
        background: #EEF5EB;
        border: 1px solid #C8D9BE;
        border-left: 4px solid #0D7A72;
        border-radius: 8px;
        padding: 0.55rem 0.95rem;
        font-size: 0.78rem;
        color: #214032;
        margin-bottom: 1.0rem;
    }
    .metric-box {
        background: #FFFFFF;
        border: 1px solid #D3E1C8;
        border-top: 4px solid #1B5E3A;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 6px rgba(27,94,58,0.05);
        height: 100%;
    }
    .metric-box.teal { border-top-color: #0D7A72; }
    .metric-box.sage { border-top-color: #5C9E31; }
    .m-label { font-size: 0.75rem; font-weight: 600; color: #54665B; text-transform: uppercase; letter-spacing: 0.5px; }
    .m-val { font-size: 1.92rem; font-weight: 700; color: #164A2E; line-height: 1.2; margin: 0.16rem 0; }
    .m-sub { font-size: 0.78rem; color: #4A5B50; line-height: 1.42; }
    .badge-broad {
        display: inline-block; background: #E3F3E8; color: #165B33;
        padding: 0.16rem 0.55rem; border-radius: 999px; font-size: 0.71rem; font-weight: 600;
        border: 1px solid #B6DFC2;
    }
    .badge-mod {
        display: inline-block; background: #E6F4F1; color: #0E5A54;
        padding: 0.16rem 0.55rem; border-radius: 999px; font-size: 0.71rem; font-weight: 600;
        border: 1px solid #A8DCD5;
    }
    .badge-exp {
        display: inline-block; background: #FEF3C7; color: #92400E;
        padding: 0.16rem 0.55rem; border-radius: 999px; font-size: 0.71rem; font-weight: 600;
        border: 1px solid #FCD34D;
    }
    .alert-ood {
        background: #FFF7ED; border-left: 4px solid #D97706;
        padding: 0.75rem 1rem; border-radius: 8px; color: #7C2D12; font-size: 0.83rem;
        margin: 0.45rem 0;
    }
    .alert-ok {
        background: #ECFDF5; border-left: 4px solid #1B5E3A;
        padding: 0.75rem 1rem; border-radius: 8px; color: #14532D; font-size: 0.83rem;
        margin: 0.45rem 0;
    }
    .alert-neutral {
        background: #EFF6F5; border-left: 4px solid #0D7A72;
        padding: 0.75rem 1rem; border-radius: 8px; color: #134E4A; font-size: 0.83rem;
        margin: 0.45rem 0;
    }
    .section-note {
        font-size: 0.79rem; color: #56655C; font-style: italic; margin-top: -0.35rem; margin-bottom: 0.7rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# FEATURE DEFINITIONS & GROUPINGS
# ------------------------------------------------------------------------------
FEATURE_LABELS = {
    "ROA": ("ROA (%)", "Profitability", "Recurring income before interest / Total assets (%)"),
    "Gross_Margin": ("Gross Margin (%)", "Profitability", "Gross profit / Net operating sales (%)"),
    "Book_Value_Per_Share": ("Book Value / Share (NTD)", "Valuation", "Adjusted shareholders' equity / Common shares"),
    "Sales_Per_Share": ("Sales / Share (NTD)", "Efficiency", "Net operating revenue / Common shares"),
    "Recurring_EPS": ("Recurring EPS (NTD)", "Profitability", "Recurring net income / Weighted common shares"),
    "Dividend_Yield": ("Dividend Yield (%)", "Valuation", "Annual cash dividend / Market price (%)"),
    "Tobins_Q": ("Tobin's Q", "Valuation", "Market value / Asset replacement cost"),
    "Current_Ratio": ("Current Ratio (%)", "Liquidity", "Current assets / Current liabilities (%)"),
    "Debt_to_Assets": ("Debt-to-Assets (%)", "Solvency", "Total liabilities / Total assets (%)"),
    "Debt_to_Equity": ("Debt-to-Equity (%)", "Solvency", "Total liabilities / Shareholders' equity (%)"),
    "LT_Cap_to_Fixed_Assets": ("LT Capital / Fixed Assets (%)", "Solvency", "(LT debt + Equity) / Fixed assets (%)"),
    "Total_Asset_Turnover": ("Total Asset Turnover (x)", "Efficiency", "Net sales / Average total assets (times)"),
    "Cash_Flow_Adequacy_Ratio": ("Cash Flow Adequacy (%)", "Liquidity", "5-yr Operating CF / (CapEx + Inv + Dividends)"),
    "Log_Total_Assets": ("Log Total Assets", "Size & HR", "ln(Total Assets) — requires Total Assets > 0"),
    "Log_Employees": ("Log Employees", "Size & HR", "ln(1 + Total Employees)"),
    "Master_PhD_Pct": ("Master / PhD Share (%)", "Size & HR", "Combined Master's & PhD employee share (%)"),
    "Average_Seniority": ("Avg. Employee Seniority (yrs)", "Size & HR", "Mean employee tenure (years)"),
    "Average_Age": ("Avg. Employee Age (yrs)", "Size & HR", "Mean workforce age (years)"),
    "Board_Seats": ("Board Seats", "Governance", "Total seats on Board of Directors (> 0)"),
    "Num_Supervisors": ("Number of Supervisors", "Governance", "Statutory supervisors count"),
    "Board_Ownership_Pct": ("Board Ownership (%)", "Governance", "Shareholding held by board members (%)"),
    "Main_Shareholders_Pct": ("Main Shareholders (%)", "Governance", "Major blockholders shareholding (%)"),
    "Board_Pledged_Pct": ("Board Pledged Shares (%)", "Governance", "Board-held shares pledged as collateral (%)"),
    "Dir_Liability_Ins": ("D&O Liability Insurance (0/1)", "Governance", "1 = Insured, 0 = Not Insured"),
    "Indep_Interlocking": ("Indep. Interlocking (0/1)", "Governance", "1 = Yes, 0 = No"),
}

GROUPS = {
    "Core Financial Indicators (13)": [
        "ROA", "Gross_Margin", "Book_Value_Per_Share", "Sales_Per_Share",
        "Recurring_EPS", "Dividend_Yield", "Tobins_Q", "Current_Ratio",
        "Debt_to_Assets", "Debt_to_Equity", "LT_Cap_to_Fixed_Assets",
        "Total_Asset_Turnover", "Cash_Flow_Adequacy_Ratio",
    ],
    "Size & Human Capital (5)": [
        "Log_Total_Assets", "Log_Employees", "Master_PhD_Pct",
        "Average_Seniority", "Average_Age",
    ],
    "Board & Corporate Governance (7)": [
        "Board_Seats", "Num_Supervisors", "Board_Ownership_Pct",
        "Main_Shareholders_Pct", "Board_Pledged_Pct",
        "Dir_Liability_Ins", "Indep_Interlocking",
    ],
}

BINARY_COLS = {"Dir_Liability_Ins", "Indep_Interlocking"}

PALETTE = {
    "forest": "#1B5E3A",
    "deep": "#164A2E",
    "teal": "#0D7A72",
    "sage": "#689F38",
    "muted": "#8A9A90",
    "red": "#B83A2D",
    "amber": "#D97706",
}

PILLAR_SHORT = {
    "Environment Score": "Environment (E)",
    "Social Score": "Social (S)",
    "Governance Score": "Governance (G)",
}

# ------------------------------------------------------------------------------
# PURE ANALYTICAL HELPERS (TESTABLE WITHOUT STREAMLIT RUNTIME)
# ------------------------------------------------------------------------------
def badge_html(level, text):
    cls = {"Broad": "badge-broad", "Moderate": "badge-mod", "Exploratory": "badge-exp"}.get(level, "badge-mod")
    return f"<span class='{cls}'>{text}</span>"


def analyze_ood(input_dict, valid_cols, feat_stats):
    """Identify inputs outside training P1-P99 (winsorized) or P5-P95 (tail)."""
    outside_p1_p99 = []
    outside_p5_p95 = []
    for col in valid_cols:
        if col in BINARY_COLS:
            continue
        val = float(input_dict[col])
        st_c = feat_stats[col]
        if val < st_c["min"] or val > st_c["max"]:
            side = "below" if val < st_c["min"] else "above"
            outside_p1_p99.append((col, val, st_c["min"], st_c["max"], side))
        elif val < st_c["p05"] or val > st_c["p95"]:
            side = "below" if val < st_c["p05"] else "above"
            outside_p5_p95.append((col, val, st_c["p05"], st_c["p95"], side))
    return outside_p1_p99, outside_p5_p95


def preprocess_row(input_dict, bundle):
    valid_cols = bundle["valid_cols"]
    bounds = bundle["winsor_bounds"]
    scaler = bundle["scaler"]
    clipped = {c: float(np.clip(float(input_dict[c]), bounds[c][0], bounds[c][1])) for c in valid_cols}
    df_w = pd.DataFrame([clipped], columns=valid_cols)
    X_s = pd.DataFrame(scaler.transform(df_w), columns=valid_cols)
    return df_w, X_s


def predict_with_uncertainty(input_dict, bundle, ind_meta):
    """
    Returns point prediction plus two complementary uncertainty indicators:
      1. Ensemble dispersion across the 200 individual Random Forest trees (P10-P90, std)
      2. Empirical out-of-sample test error bands (+/- MAE & empirical P10-P90 residuals)
    """
    _, X_s = preprocess_row(input_dict, bundle)
    X_np = X_s.values
    results = {}
    for pillar, model in bundle["models"].items():
        tree_preds = np.array([tree.predict(X_np)[0] for tree in model.estimators_], dtype=float)
        point = float(np.mean(tree_preds))
        met = ind_meta["metrics"][pillar]
        bm = ind_meta["pillar_benchmarks"][pillar]
        pct = max(1, min(99, int(np.searchsorted(np.asarray(bm["quantiles"], dtype=float), point, side="right"))))
        results[pillar] = {
            "pred": point,
            "tree_std": float(np.std(tree_preds)),
            "tree_p10": float(np.percentile(tree_preds, 10)),
            "tree_p90": float(np.percentile(tree_preds, 90)),
            "mae_low": max(0.0, point - met["mae_test"]),
            "mae_high": min(100.0, point + met["mae_test"]),
            "emp_p10": max(0.0, point + met["resid_p10"]),
            "emp_p90": min(100.0, point + met["resid_p90"]),
            "percentile": pct,
            "diff_median": point - bm["median"],
        }
    return results, X_s


def compute_single_shap(model, X_s):
    if not HAS_SHAP:
        return None, None
    expl = shap.TreeExplainer(model)
    sv = expl.shap_values(X_s)
    if isinstance(sv, list):
        sv = sv[0]
    sv_1d = np.asarray(sv, dtype=float).reshape(-1)
    base_val = expl.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = float(np.asarray(base_val, dtype=float).reshape(-1)[0])
    else:
        base_val = float(base_val)
    return base_val, sv_1d


def feature_status_vs_sector(col, val, st_c):
    if col in BINARY_COLS:
        return "Adopted (1)" if int(round(val)) == 1 else "Not Adopted (0)"
    if val < st_c["min"] or val > st_c["max"]:
        return "Out of P1–P99"
    if val < st_c["p25"]:
        return "Bottom Quartile (<P25)"
    if val < st_c["median"]:
        return "Lower-Mid (P25–P50)"
    if val < st_c["p75"]:
        return "Upper-Mid (P50–P75)"
    return "Top Quartile (>=P75)"


def norm_percentile_score(val, st_c):
    if st_c.get("is_binary", False):
        return 100.0 if float(val) >= 0.5 else 0.0
    if st_c["p95"] - st_c["p05"] < 1e-9:
        return 50.0
    return float(np.clip((float(val) - st_c["p05"]) / (st_c["p95"] - st_c["p05"]) * 100.0, 0.0, 100.0))


def csv_template_bytes(valid_cols, feat_stats):
    row = {c: (int(round(feat_stats[c]["median"])) if c in BINARY_COLS else round(feat_stats[c]["median"], 3)) for c in valid_cols}
    return pd.DataFrame([row]).to_csv(index=False).encode("utf-8")


@st.cache_resource
def load_metadata():
    meta_path = os.path.join(MODELS_DIR, "metadata.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_bundle(bundle_file):
    return joblib.load(os.path.join(MODELS_DIR, bundle_file))


# ------------------------------------------------------------------------------
# STREAMLIT APP
# ------------------------------------------------------------------------------
def main():
    metadata = load_metadata()

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-kicker">Phase 3 — Interactive Website MVP</div>
            <div class="hero-title">TAIWAN ESG INTELLIGENCE</div>
            <div class="hero-tagline">Understand. Predict. Benchmark. Improve.</div>
            <div class="hero-desc">The financial foundations of corporate sustainability — a machine-learning platform transforming lagged corporate fundamentals into disaggregated ESG insights.</div>
        </div>
        <div class="gov-strip">
            <strong>Built-in Guardrails:</strong>
            (1) Predictive association only — <em>not causality</em> &nbsp;|&nbsp;
            (2) Sector applicability &amp; sample disclosure &nbsp;|&nbsp;
            (3) Point-in-time 1-yr lag (t−1 → t), train-only scaling &nbsp;|&nbsp;
            (4) Uncertainty intervals &amp; OOD alerts &nbsp;|&nbsp;
            (5) NTPU/TEJ compliant — <em>no raw firm-level data hosted</em>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if metadata is None:
        st.error(
            "**Model artifacts not found (`models/metadata.json`).**\n\n"
            "Run this once inside the folder containing `save_models_mvp.py` and `cleaned_esg_all4.csv`:\n\n"
            "`python save_models_mvp.py`\n\n"
            "Then refresh this browser tab."
        )
        st.stop()

    industries = list(metadata["industries"].keys())

    # ------------------------------------------------------------------
    # SIDEBAR
    # ------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### MVP Modules")
        page = st.radio(
            "Navigate",
            [
                "1. Market Overview",
                "2. Company Profile",
                "3. Peer Benchmark",
                "4. AI Explanation",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### Active Sector & Profile")
        selected_industry = st.selectbox("Industry Sector", industries, index=0)
        ind_meta = metadata["industries"][selected_industry]
        bundle = load_bundle(ind_meta["bundle_file"])
        valid_cols = ind_meta["valid_cols"]
        feat_stats = ind_meta["feature_stats"]

        app_info = ind_meta["applicability"]
        st.markdown(
            f"{badge_html(app_info['level'], app_info['label'])} &nbsp; "
            f"<span style='font-size:0.78rem;color:#4B5B51;'>n = {ind_meta['sample_size']:,} | {ind_meta['n_features']}/25 vars</span>",
            unsafe_allow_html=True,
        )
        if selected_industry == "Financial Services":
            st.caption(
                f"Exploratory scope: {len(ind_meta['excluded_cols'])} non-financial ratios excluded "
                "(regularized depth = 6)."
            )

        company_name = st.text_input("Company Name / Label (Optional)", value="Target Firm")

        state_key = f"mvp_inputs_{selected_industry}"
        ver_key = f"mvp_ver_{selected_industry}"
        csv_sig_key = f"mvp_csv_sig_{selected_industry}"

        if state_key not in st.session_state:
            st.session_state[state_key] = {
                c: (int(round(feat_stats[c]["median"])) if c in BINARY_COLS else round(float(feat_stats[c]["median"]), 2))
                for c in valid_cols
            }
            st.session_state[ver_key] = 0

        st.caption("**Quick-Load Aggregate Profile**")
        q1, q2, q3 = st.columns(3)
        with q1:
            if st.button("Median", use_container_width=True, help="Sector median profile (aggregate)"):
                st.session_state[state_key] = {
                    c: (int(round(feat_stats[c]["median"])) if c in BINARY_COLS else round(float(feat_stats[c]["median"]), 2))
                    for c in valid_cols
                }
                st.session_state[ver_key] += 1
                st.rerun()
        with q2:
            if st.button("Top 25%", use_container_width=True, help="Aggregate median of top-quartile ESG firms"):
                tp = ind_meta["top25_profile"]
                st.session_state[state_key] = {
                    c: (int(tp[c]) if c in BINARY_COLS else round(float(tp[c]), 2))
                    for c in valid_cols
                }
                st.session_state[ver_key] += 1
                st.rerun()
        with q3:
            if st.button("Bot 25%", use_container_width=True, help="Aggregate median of bottom-quartile ESG firms"):
                bp = ind_meta["bot25_profile"]
                st.session_state[state_key] = {
                    c: (int(bp[c]) if c in BINARY_COLS else round(float(bp[c]), 2))
                    for c in valid_cols
                }
                st.session_state[ver_key] += 1
                st.rerun()

        st.download_button(
            "Download Input CSV Template",
            data=csv_template_bytes(valid_cols, feat_stats),
            file_name=f"taiwan_esg_template_{selected_industry.split()[0].lower()}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        up_file = st.file_uploader("Load Company Row (.csv)", type=["csv"])
        if up_file is not None:
            sig = f"{up_file.name}_{up_file.size}"
            if st.session_state.get(csv_sig_key) != sig:
                try:
                    up_df = pd.read_csv(up_file)
                    if len(up_df) >= 1:
                        loaded_n = 0
                        for c in valid_cols:
                            if c in up_df.columns and pd.notna(up_df.loc[0, c]):
                                raw_v = float(up_df.loc[0, c])
                                st.session_state[state_key][c] = int(round(raw_v)) if c in BINARY_COLS else round(raw_v, 3)
                                loaded_n += 1
                        st.session_state[csv_sig_key] = sig
                        st.session_state[ver_key] += 1
                        st.success(f"Loaded {loaded_n}/{len(valid_cols)} indicators (in-memory only).")
                        st.rerun()
                except Exception as exc:
                    st.error(f"Could not read CSV: {exc}")

        st.divider()
        with st.expander("Product Roadmap (Phase 4 & 5)"):
            st.caption(
                "**Current:** Phase 3 — MVP (4 Core Modules)\n\n"
                "**Planned — Phase 4 (Decision Support):**\n"
                "• Financial Readiness Index\n"
                "• ESG Scenario Simulator\n"
                "• CEO Strategic Action Center\n"
                "• ESG Early Warning System\n\n"
                "**Planned — Phase 5 (Commercialization):**\n"
                "• Accounts, Watchlists, PDF Reports\n"
                "• Database, API & Access Governance"
            )

    current_inputs = st.session_state[state_key]
    widget_ver = st.session_state[ver_key]
    pred_bundle, X_scaled = predict_with_uncertainty(current_inputs, bundle, ind_meta)
    ood_hard, ood_tail = analyze_ood(current_inputs, valid_cols, feat_stats)

    # ==================================================================
    # MODULE 1: MARKET OVERVIEW
    # ==================================================================
    if page.startswith("1."):
        st.subheader("Market Overview — Aggregate Taiwan ESG Landscape")
        st.markdown(
            "<div class='section-note'>All charts display aggregate sector- and year-level statistics only. "
            "No individual firm-level TEJ records are stored or exposed.</div>",
            unsafe_allow_html=True,
        )

        mo = metadata.get("market_overview", {})
        total_n = metadata.get("active_sector_n", 0)
        yr_range = (
            f"{metadata['year_min']}–{metadata['year_max']}"
            if metadata.get("has_year") and metadata.get("year_min") is not None
            else "Panel Window"
        )
        ps = mo.get("pillar_summary", {})

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                f"<div class='metric-box'><div class='m-label'>Active Panel Sample</div>"
                f"<div class='m-val'>{total_n:,}</div>"
                f"<div class='m-sub'>Firm-years across {len(industries)} sectors ({yr_range})<br/>Initial pool: {metadata.get('initial_pool_n', 0):,}</div></div>",
                unsafe_allow_html=True,
            )
        for col_box, pillar, cls_name in [
            (k2, "Environment Score", "teal"),
            (k3, "Social Score", "sage"),
            (k4, "Governance Score", ""),
        ]:
            p_info = ps.get(pillar, {})
            with col_box:
                st.markdown(
                    f"<div class='metric-box {cls_name}'><div class='m-label'>{PILLAR_SHORT[pillar]}</div>"
                    f"<div class='m-val'>{p_info.get('median', 0):.1f}</div>"
                    f"<div class='m-sub'>Market Median | Mean: {p_info.get('mean', 0):.1f}<br/>"
                    f"IQR (P25–P75): {p_info.get('p25', 0):.1f} – {p_info.get('p75', 0):.1f}</div></div>",
                    unsafe_allow_html=True,
                )

        st.write("")
        c_left, c_right = st.columns([1.05, 1.25], gap="large")

        with c_left:
            st.markdown("#### Sector Coverage & Applicability Scope")
            sec_rows = []
            for ind_n in industries:
                im = metadata["industries"][ind_n]
                sec_rows.append({
                    "Sector": ind_n,
                    "Observations": im["sample_size"],
                    "Share (%)": round(im["sample_size"] / max(total_n, 1) * 100.0, 1),
                    "Vars": im["n_features"],
                    "Scope": im["applicability"]["level"],
                })
            sec_df = pd.DataFrame(sec_rows).sort_values("Observations", ascending=True)
            fig_sec = px.bar(
                sec_df,
                x="Observations",
                y="Sector",
                orientation="h",
                text=sec_df.apply(lambda r: f"{r['Observations']:,} ({r['Share (%)']:.1f}% | {r['Vars']}/25)", axis=1),
                color="Scope",
                color_discrete_map={"Broad": PALETTE["forest"], "Moderate": PALETTE["teal"], "Exploratory": PALETTE["amber"]},
            )
            fig_sec.update_traces(textposition="outside")
            fig_sec.update_layout(
                height=330, margin=dict(l=10, r=95, t=20, b=30),
                plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                legend_title="Applicability", xaxis_title="Firm-Year Observations", yaxis_title="",
                font=dict(family="Poppins", size=11),
            )
            st.plotly_chart(fig_sec, use_container_width=True)

        with c_right:
            trend_scope = st.selectbox("Annual Trend Scope", ["All Sectors (Aggregate)"] + industries, index=0)
            yr_list = mo.get("yearly_trends", []) if trend_scope.startswith("All") else metadata["industries"][trend_scope].get("yearly_trends", [])
            if yr_list:
                ydf = pd.DataFrame(yr_list)
                fig_yr = go.Figure()
                fig_yr.add_trace(go.Scatter(x=ydf["year"], y=ydf["env_median"], mode="lines+markers", name="Environment (Median)", line=dict(color=PALETTE["forest"], width=2.4)))
                fig_yr.add_trace(go.Scatter(x=ydf["year"], y=ydf["soc_median"], mode="lines+markers", name="Social (Median)", line=dict(color=PALETTE["sage"], width=2.4)))
                fig_yr.add_trace(go.Scatter(x=ydf["year"], y=ydf["gov_median"], mode="lines+markers", name="Governance (Median)", line=dict(color=PALETTE["teal"], width=2.4)))
                fig_yr.update_layout(
                    height=295, margin=dict(l=20, r=20, t=15, b=35),
                    plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                    yaxis_title="Median TESG Score (0–100)", xaxis_title="ESG Reporting Year",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    font=dict(family="Poppins", size=11),
                )
                st.plotly_chart(fig_yr, use_container_width=True)
            else:
                st.info("Annual trend chart appears automatically when `ESG_Year` is present in `cleaned_esg_all4.csv`.")

        st.markdown("#### Cross-Sector ESG Score Distribution (P10 – P25 – Median – P75 – P90)")
        dist_pillar = st.radio("Select Pillar", metadata["pillars"], horizontal=True, format_func=lambda p: PILLAR_SHORT[p])
        fig_dist = go.Figure()
        for ind_n in industries:
            r = metadata["industries"][ind_n]["pillar_benchmarks"][dist_pillar]
            fig_dist.add_trace(go.Scatter(x=[r["p10"], r["p90"]], y=[ind_n, ind_n], mode="lines", line=dict(color="#C8D9BE", width=6), showlegend=False, hoverinfo="skip"))
            fig_dist.add_trace(go.Scatter(x=[r["p25"], r["p75"]], y=[ind_n, ind_n], mode="lines", line=dict(color=PALETTE["teal"], width=12), showlegend=False, hoverinfo="skip"))
            fig_dist.add_trace(go.Scatter(
                x=[r["median"]], y=[ind_n], mode="markers+text",
                marker=dict(color=PALETTE["deep"], size=13, line=dict(color="white", width=2)),
                text=[f"Med {r['median']:.1f}"], textposition="top center", showlegend=False,
                hovertemplate=f"{ind_n}<br>P10={r['p10']:.1f} | P25={r['p25']:.1f} | Med={r['median']:.1f} | P75={r['p75']:.1f} | P90={r['p90']:.1f}<extra></extra>",
            ))
        fig_dist.update_layout(
            height=275, margin=dict(l=20, r=25, t=20, b=35),
            xaxis_title=f"{PILLAR_SHORT[dist_pillar]} (0–100 Scale)", xaxis_range=[10, 100],
            plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
            font=dict(family="Poppins", size=11),
        )
        st.plotly_chart(fig_dist, use_container_width=True)

        st.markdown("#### Model Applicability, Out-of-Sample Accuracy & Temporal Robustness Matrix")
        st.markdown(
            "<div class='section-note'>Compares pooled 80/20 test accuracy against a stricter temporal split "
            "(Train ≤ 2022 → Test ≥ 2023) to surface panel persistence and look-ahead sensitivity.</div>",
            unsafe_allow_html=True,
        )
        audit_rows = []
        for ind_n in industries:
            im = metadata["industries"][ind_n]
            tm_all = im.get("temporal_metrics", {})
            for p_n in metadata["pillars"]:
                m = im["metrics"][p_n]
                tm = tm_all.get(p_n)
                audit_rows.append({
                    "Sector": ind_n,
                    "Pillar": PILLAR_SHORT[p_n],
                    "n": im["sample_size"],
                    "Vars": f"{im['n_features']}/25",
                    "Scope": im["applicability"]["level"],
                    "R² Train": f"{m['r2_train']:.3f}",
                    "R² Test (80/20)": f"{m['r2_test']:.3f}",
                    "Overfit Gap": f"{m['overfit_gap']:.3f}",
                    "RMSE": f"{m['rmse_test']:.2f}",
                    "MAE": f"{m['mae_test']:.2f}",
                    "MAPE (%)": f"{m['mape_test']:.1f}%",
                    "R² Temporal (≥2023)": f"{tm['r2_test']:.3f}" if tm else "N/A",
                })
        st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

        st.warning(
            "**Out-of-Sample Scope Notice:** A large share of Taiwanese public firm observations typically sits in "
            "*Traditional Manufacturing & Others* and *Electronic & IT*. Treat results for smaller or distinct sectors "
            "(especially *Financial Services*) as exploratory rather than universally generalizable."
        )

    # ==================================================================
    # MODULE 2: COMPANY PROFILE
    # ==================================================================
    elif page.startswith("2."):
        st.subheader(f"Company Profile — Lagged Fundamental Assessment ({company_name})")
        st.markdown(
            "<div class='section-note'>Enter lagged (year t−1) fiscal year-end consolidated indicators "
            "to generate model-implied year t ESG pillar estimates with uncertainty intervals. "
            "Outputs represent historical statistical association, not causal forecasts.</div>",
            unsafe_allow_html=True,
        )

        with st.expander(f"Edit Lagged Indicators (Year t−1) — {selected_industry} ({ind_meta['n_features']}/25 active)", expanded=True):
            cols_ui = st.columns(3)
            for idx, (grp_name, grp_cols) in enumerate(GROUPS.items()):
                with cols_ui[idx]:
                    st.markdown(f"**{grp_name}**")
                    for col in grp_cols:
                        if col not in valid_cols:
                            st.caption(f"_{FEATURE_LABELS[col][0]} — Excluded in {selected_industry}_")
                            continue
                        lbl, _, tip = FEATURE_LABELS[col]
                        st_c = feat_stats[col]
                        if col in BINARY_COLS:
                            current_inputs[col] = st.selectbox(
                                lbl,
                                options=[0, 1],
                                index=int(round(current_inputs[col])),
                                format_func=lambda x: "1 — Yes" if x == 1 else "0 — No",
                                help=tip,
                                key=f"in_{selected_industry}_{col}_v{widget_ver}",
                            )
                        else:
                            step_v = 0.5 if abs(st_c["median"]) > 5 else 0.1
                            current_inputs[col] = st.number_input(
                                lbl,
                                value=float(current_inputs[col]),
                                step=step_v,
                                format="%.2f",
                                help=f"{tip} | Train P1–P99: [{st_c['min']:.2f}, {st_c['max']:.2f}] | Median: {st_c['median']:.2f}",
                                key=f"in_{selected_industry}_{col}_v{widget_ver}",
                            )

        # Recompute with freshest edited inputs
        pred_bundle, X_scaled = predict_with_uncertainty(current_inputs, bundle, ind_meta)
        ood_hard, ood_tail = analyze_ood(current_inputs, valid_cols, feat_stats)

        cont_count = len([c for c in valid_cols if c not in BINARY_COLS])
        in_range_n = cont_count - len(ood_hard)
        if ood_hard:
            feat_txt = ", ".join([f"{FEATURE_LABELS[c][0]} ({v:.2f}, range {lo:.1f}–{hi:.1f})" for c, v, lo, hi, _ in ood_hard[:5]])
            st.markdown(
                f"<div class='alert-ood'><strong>⚠️ Out-of-Distribution (OOD) Warning ({in_range_n}/{cont_count} continuous inputs inside training P1–P99):</strong> "
                f"Indicators clipped to training bounds: <em>{feat_txt}</em>"
                f"{' ...' if len(ood_hard) > 5 else ''}. Reliability typically drops outside the training domain.</div>",
                unsafe_allow_html=True,
            )
        elif ood_tail:
            tail_txt = ", ".join([FEATURE_LABELS[c][0] for c, _, _, _, _ in ood_tail[:5]])
            st.markdown(
                f"<div class='alert-neutral'><strong>ℹ️ Tail-Region Notice ({in_range_n}/{cont_count} inside P1–P99; {len(ood_tail)} in P1–P5 or P95–P99):</strong> "
                f"Extreme-tail values in: <em>{tail_txt}</em>. Review uncertainty intervals carefully.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='alert-ok'><strong>✅ Within Training Domain ({in_range_n}/{cont_count} continuous indicators inside P5–P95):</strong> "
                f"All inputs lie within typical historical {selected_industry} support.</div>",
                unsafe_allow_html=True,
            )

        st.write("")
        st.markdown("#### Predicted ESG Pillar Scores with Uncertainty Intervals")
        p_cols = st.columns(3)
        for i, (pillar, cls_name) in enumerate([("Environment Score", ""), ("Social Score", "sage"), ("Governance Score", "teal")]):
            res = pred_bundle[pillar]
            met = ind_meta["metrics"][pillar]
            bm = ind_meta["pillar_benchmarks"][pillar]
            with p_cols[i]:
                st.markdown(
                    f"""
                    <div class="metric-box {cls_name}">
                        <div class="m-label">{PILLAR_SHORT[pillar]}</div>
                        <div class="m-val">{res['pred']:.1f} <span style="font-size:0.9rem;color:#6C7A70;">/ 100</span></div>
                        <div class="m-sub">
                            <strong>{res['percentile']}th percentile</strong> ({res['diff_median']:+.1f} vs. median {bm['median']:.1f})<br/>
                            <span style="color:#164A2E;"><strong>Test-error band (±MAE):</strong> {res['mae_low']:.1f} – {res['mae_high']:.1f}</span><br/>
                            <span style="color:#4A5B50;">Tree spread (P10–P90): {res['tree_p10']:.1f} – {res['tree_p90']:.1f} (σ={res['tree_std']:.1f})</span><br/>
                            <span style="color:#6A7A70;">Test R²={met['r2_test']:.3f} | RMSE={met['rmse_test']:.1f}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.write("")
        fig_u = go.Figure()
        p_names_short = [PILLAR_SHORT[p] for p in metadata["pillars"]]
        for idx_p, p in enumerate(metadata["pillars"]):
            r = pred_bundle[p]
            fig_u.add_trace(go.Scatter(
                x=[r["emp_p10"], r["emp_p90"]], y=[p_names_short[idx_p], p_names_short[idx_p]],
                mode="lines", line=dict(color="#D7E6D1", width=18),
                name="Empirical 80% Test Residual Interval" if idx_p == 0 else None,
                showlegend=(idx_p == 0),
            ))
            fig_u.add_trace(go.Scatter(
                x=[r["tree_p10"], r["tree_p90"]], y=[p_names_short[idx_p], p_names_short[idx_p]],
                mode="lines", line=dict(color=PALETTE["teal"], width=8),
                name="RF Ensemble Spread (200 Trees P10–P90)" if idx_p == 0 else None,
                showlegend=(idx_p == 0),
            ))
            fig_u.add_trace(go.Scatter(
                x=[r["pred"]], y=[p_names_short[idx_p]],
                mode="markers+text",
                marker=dict(color=PALETTE["deep"], size=13, line=dict(color="white", width=2)),
                text=[f"{r['pred']:.1f}"], textposition="top center",
                name="Point Prediction" if idx_p == 0 else None,
                showlegend=(idx_p == 0),
            ))
        fig_u.update_layout(
            title="Prediction Uncertainty Breakdown (Tree Dispersion vs. Out-of-Sample Residual Interval)",
            xaxis_title="Predicted TESG Score (0–100 Scale)", xaxis_range=[0, 100],
            height=260, margin=dict(l=20, r=20, t=45, b=35),
            plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            font=dict(family="Poppins", size=10.5),
        )
        st.plotly_chart(fig_u, use_container_width=True)

        st.markdown("#### Optional Check: Compare vs. Disclosed ESG Score")
        st.markdown(
            "<div class='section-note'>A large gap flags divergence from historical fundamental patterns—"
            "a prompt for qualitative due diligence, not proof of greenwashing or misconduct.</div>",
            unsafe_allow_html=True,
        )
        gc1, gc2, gc3 = st.columns(3)
        d_e = gc1.number_input("Disclosed E Score (0 = skip)", 0.0, 100.0, 0.0, 0.5)
        d_s = gc2.number_input("Disclosed S Score (0 = skip)", 0.0, 100.0, 0.0, 0.5)
        d_g = gc3.number_input("Disclosed G Score (0 = skip)", 0.0, 100.0, 0.0, 0.5)
        for p_n, d_v in [("Environment Score", d_e), ("Social Score", d_s), ("Governance Score", d_g)]:
            if d_v > 0:
                gap = d_v - pred_bundle[p_n]["pred"]
                mae_p = ind_meta["metrics"][p_n]["mae_test"]
                if abs(gap) > max(8.0, 1.5 * mae_p):
                    st.markdown(
                        f"<div class='alert-ood'><strong>Divergence Flag — {PILLAR_SHORT[p_n]}:</strong> "
                        f"Disclosed ({d_v:.1f}) vs. model-implied ({pred_bundle[p_n]['pred']:.1f}) gap is <strong>{gap:+.1f} pts</strong> "
                        f"(exceeds 1.5× MAE = ±{1.5*mae_p:.1f}). Recommend manual review of sustainability disclosures.</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"<div class='alert-neutral'><strong>Within Expected Range — {PILLAR_SHORT[p_n]}:</strong> "
                        f"Disclosed ({d_v:.1f}) vs. model-implied ({pred_bundle[p_n]['pred']:.1f}) gap is {gap:+.1f} pts.</div>",
                        unsafe_allow_html=True,
                    )

        brief = [
            "TAIWAN ESG INTELLIGENCE — COMPANY ESG BRIEF (PHASE 3 MVP)",
            f"Company Label: {company_name}",
            f"Sector: {selected_industry} (n = {ind_meta['sample_size']:,}, {ind_meta['n_features']}/25 vars)",
            f"Applicability Tier: {app_info['label']}",
            f"Inputs Inside Training P1-P99: {in_range_n}/{cont_count}",
            "-" * 65,
        ]
        for p_n in metadata["pillars"]:
            r = pred_bundle[p_n]
            m = ind_meta["metrics"][p_n]
            brief.append(
                f"{PILLAR_SHORT[p_n]:18s}: {r['pred']:.2f} | ±MAE [{r['mae_low']:.1f}, {r['mae_high']:.1f}] "
                f"| Tree P10-P90 [{r['tree_p10']:.1f}, {r['tree_p90']:.1f}] | {r['percentile']}th pct | Test R2={m['r2_test']:.3f}"
            )
        if ood_hard:
            brief.append("-" * 65)
            brief.append("OOD WARNING (Clipped to P1-P99): " + ", ".join([x[0] for x in ood_hard]))
        brief.append("-" * 65)
        brief.append("DISCLAIMER: Non-causal predictive associations only. Not investment or management advice.")
        st.download_button(
            "Download Company Brief (.txt)",
            data="\n".join(brief).encode("utf-8"),
            file_name=f"Taiwan_ESG_Brief_{company_name.replace(' ', '_')}.txt",
            mime="text/plain",
        )

    # ==================================================================
    # MODULE 3: PEER BENCHMARK
    # ==================================================================
    elif page.startswith("3."):
        st.subheader(f"Peer Benchmark — {company_name} vs. {selected_industry}")
        st.markdown(
            "<div class='section-note'>Benchmarks against anonymized sector quartiles (P25, Median, P75) "
            "to comply with TEJ data licensing. You can optionally upload your own peer CSV (in-memory only).</div>",
            unsafe_allow_html=True,
        )

        p_labels = [PILLAR_SHORT[p] for p in metadata["pillars"]]
        fig_bm = go.Figure()
        fig_bm.add_trace(go.Bar(name="Sector P25", x=p_labels, y=[ind_meta["pillar_benchmarks"][p]["p25"] for p in metadata["pillars"]], marker_color="#CBD5CE"))
        fig_bm.add_trace(go.Bar(name="Sector Median", x=p_labels, y=[ind_meta["pillar_benchmarks"][p]["median"] for p in metadata["pillars"]], marker_color="#789987"))
        fig_bm.add_trace(go.Bar(name="Sector P75 (Top Quartile)", x=p_labels, y=[ind_meta["pillar_benchmarks"][p]["p75"] for p in metadata["pillars"]], marker_color=PALETTE["sage"]))
        fig_bm.add_trace(go.Bar(name=f"{company_name} (Predicted)", x=p_labels, y=[pred_bundle[p]["pred"] for p in metadata["pillars"]], marker_color=PALETTE["deep"]))
        fig_bm.update_layout(
            barmode="group", yaxis_title="TESG Score (0–100 Scale)", yaxis_range=[0, 100],
            height=340, margin=dict(l=20, r=20, t=25, b=35),
            plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            font=dict(family="Poppins", size=11),
        )
        st.plotly_chart(fig_bm, use_container_width=True)

        c_r1, c_r2 = st.columns([1.05, 1.15], gap="large")
        with c_r1:
            st.markdown("#### Fundamental Profile Radar (P05–P95 Normalized)")
            radar_candidates = [
                "Log_Total_Assets", "Master_PhD_Pct", "Average_Seniority",
                "ROA", "Tobins_Q", "Debt_to_Assets", "Cash_Flow_Adequacy_Ratio",
                "Board_Ownership_Pct", "Board_Pledged_Pct",
            ]
            radar_cols = [c for c in radar_candidates if c in valid_cols]
            r_names = [FEATURE_LABELS[c][0] for c in radar_cols]
            r_target = [norm_percentile_score(current_inputs[c], feat_stats[c]) for c in radar_cols]
            r_med = [norm_percentile_score(feat_stats[c]["median"], feat_stats[c]) for c in radar_cols]
            r_top = [norm_percentile_score(ind_meta["top25_profile"][c], feat_stats[c]) for c in radar_cols]

            fig_rad = go.Figure()
            fig_rad.add_trace(go.Scatterpolar(r=r_top + [r_top[0]], theta=r_names + [r_names[0]], fill="toself", name="Top-25% ESG Aggregate", line=dict(color=PALETTE["sage"], dash="dash"), opacity=0.42))
            fig_rad.add_trace(go.Scatterpolar(r=r_med + [r_med[0]], theta=r_names + [r_names[0]], name="Sector Median", line=dict(color="#6B7D72", width=2)))
            fig_rad.add_trace(go.Scatterpolar(r=r_target + [r_target[0]], theta=r_names + [r_names[0]], fill="toself", name=company_name, line=dict(color=PALETTE["deep"], width=2.5), opacity=0.55))
            fig_rad.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=9))),
                height=370, margin=dict(l=45, r=45, t=25, b=35),
                legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
                font=dict(family="Poppins", size=10),
            )
            st.plotly_chart(fig_rad, use_container_width=True)

        with c_r2:
            st.markdown("#### Indicator Quartile Diagnostic Table")
            diag_rows = []
            for c in valid_cols:
                val = float(current_inputs[c])
                sc = feat_stats[c]
                diag_rows.append({
                    "Indicator": FEATURE_LABELS[c][0],
                    "Category": FEATURE_LABELS[c][1],
                    "Input (t−1)": f"{val:.2f}" if c not in BINARY_COLS else str(int(round(val))),
                    "P25": f"{sc['p25']:.2f}" if c not in BINARY_COLS else "—",
                    "Median": f"{sc['median']:.2f}" if c not in BINARY_COLS else f"{sc['mean']*100:.0f}% Yes",
                    "P75": f"{sc['p75']:.2f}" if c not in BINARY_COLS else "—",
                    "Status": feature_status_vs_sector(c, val, sc),
                })
            st.dataframe(pd.DataFrame(diag_rows), use_container_width=True, height=350, hide_index=True)

        st.divider()
        st.markdown("#### Optional: Upload Your Own Peer Group (.csv)")
        st.caption(
            f"Include an optional `Company` column plus the {len(valid_cols)} indicator columns (up to 50 firms). "
            "Processed strictly in-memory and never stored."
        )
        peer_csv = st.file_uploader("Upload Peer Group CSV", type=["csv"], key="peer_upload")
        if peer_csv is not None:
            try:
                pdf = pd.read_csv(peer_csv).head(50)
                missing_req = [c for c in valid_cols if c not in pdf.columns]
                if missing_req:
                    st.error(f"Missing {len(missing_req)} required columns: {', '.join(missing_req[:6])}...")
                else:
                    peer_rows = []
                    for idx_r, row_s in pdf.iterrows():
                        lbl_r = str(row_s["Company"]) if "Company" in pdf.columns and pd.notna(row_s["Company"]) else f"Peer {idx_r+1}"
                        inp_r = {c: (float(row_s[c]) if pd.notna(row_s[c]) else feat_stats[c]["median"]) for c in valid_cols}
                        pr_r, _ = predict_with_uncertainty(inp_r, bundle, ind_meta)
                        ood_r, _ = analyze_ood(inp_r, valid_cols, feat_stats)
                        peer_rows.append({
                            "Company": lbl_r,
                            "Pred E": round(pr_r["Environment Score"]["pred"], 1),
                            "Pred S": round(pr_r["Social Score"]["pred"], 1),
                            "Pred G": round(pr_r["Governance Score"]["pred"], 1),
                            "Avg E/S/G": round(float(np.mean([pr_r[p]["pred"] for p in metadata["pillars"]])), 1),
                            "OOD Alerts": len(ood_r),
                        })
                    res_peers = pd.DataFrame(peer_rows).sort_values("Avg E/S/G", ascending=False)
                    st.dataframe(res_peers, use_container_width=True, hide_index=True)
                    fig_p = px.bar(
                        res_peers.melt(id_vars="Company", value_vars=["Pred E", "Pred S", "Pred G"], var_name="Pillar", value_name="Score"),
                        x="Company", y="Score", color="Pillar", barmode="group",
                        color_discrete_map={"Pred E": PALETTE["forest"], "Pred S": PALETTE["sage"], "Pred G": PALETTE["teal"]},
                    )
                    fig_p.update_layout(height=320, plot_bgcolor="#FFFFFF", font=dict(family="Poppins", size=11))
                    st.plotly_chart(fig_p, use_container_width=True)
            except Exception as exc:
                st.error(f"Could not parse peer CSV: {exc}")

    # ==================================================================
    # MODULE 4: AI EXPLANATION
    # ==================================================================
    else:
        st.subheader(f"AI Explanation — TreeSHAP & Financial Drivers ({selected_industry})")
        st.markdown(
            "<div class='alert-neutral'><strong>Non-Causal Interpretation Rule:</strong> "
            "SHAP decomposes how the trained Random Forest associates each lagged indicator (t−1) with predicted ESG scores (t). "
            "A positive contribution does <em>not</em> prove that altering that indicator causes an ESG improvement.</div>",
            unsafe_allow_html=True,
        )

        tab_ind, tab_glb, tab_cross = st.tabs([
            "Company-Level Explanation (Live TreeSHAP)",
            "Sector Global Drivers (Out-of-Sample)",
            "Cross-Sector Top-10 Heatmap",
        ])

        with tab_ind:
            ex_pillar = st.selectbox("Select ESG Pillar to Explain", metadata["pillars"], format_func=lambda p: PILLAR_SHORT[p])
            if not HAS_SHAP:
                st.warning("Install `shap` (`pip install shap`) to enable live company-level waterfall explanations.")
            else:
                base_val, sv_1d = compute_single_shap(bundle["models"][ex_pillar], X_scaled)
                top_k = st.slider("Top Drivers Shown", min_value=5, max_value=min(15, len(valid_cols)), value=min(10, len(valid_cols)))
                order = np.argsort(np.abs(sv_1d))[::-1][:top_k]
                feats_top = [FEATURE_LABELS[valid_cols[i]][0] for i in order]
                vals_top = [float(sv_1d[i]) for i in order]
                other_val = float(np.sum(sv_1d) - np.sum(vals_top))

                x_labels = ["Sector Baseline"] + feats_top + ["Other Indicators", "Predicted Score"]
                measures = ["absolute"] + ["relative"] * len(feats_top) + ["relative", "total"]
                y_vals = [base_val] + vals_top + [other_val, 0.0]
                txt_vals = [f"{base_val:.1f}"] + [f"{v:+.2f}" for v in vals_top] + [f"{other_val:+.2f}", f"{base_val + np.sum(sv_1d):.1f}"]

                fig_wf = go.Figure(go.Waterfall(
                    orientation="v", measure=measures, x=x_labels, y=y_vals,
                    text=txt_vals, textposition="outside",
                    increasing=dict(marker=dict(color=PALETTE["forest"])),
                    decreasing=dict(marker=dict(color=PALETTE["red"])),
                    totals=dict(marker=dict(color=PALETTE["teal"])),
                    connector=dict(line=dict(color="#B8C9B0", width=1.2)),
                ))
                fig_wf.update_layout(
                    title=f"Live TreeSHAP Decomposition — {company_name} | {PILLAR_SHORT[ex_pillar]}",
                    yaxis_title="Score Points (0–100)",
                    height=440, margin=dict(l=25, r=20, t=50, b=115),
                    xaxis_tickangle=-28, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                    font=dict(family="Poppins", size=10.5),
                )
                st.plotly_chart(fig_wf, use_container_width=True)

                tbl_sh = pd.DataFrame({
                    "Indicator": [FEATURE_LABELS[c][0] for c in valid_cols],
                    "Category": [FEATURE_LABELS[c][1] for c in valid_cols],
                    "Input (t−1)": [round(float(current_inputs[c]), 2) for c in valid_cols],
                    "Sector Median": [round(float(feat_stats[c]["median"]), 2) for c in valid_cols],
                    "SHAP Contribution (pts)": np.round(sv_1d, 3),
                }).sort_values("SHAP Contribution (pts)", key=np.abs, ascending=False)
                st.dataframe(tbl_sh, use_container_width=True, hide_index=True, height=300)

        with tab_glb:
            g_pillar = st.selectbox("Select Pillar", metadata["pillars"], format_func=lambda p: PILLAR_SHORT[p], key="glb_p")
            g_info = ind_meta["global_shap"][g_pillar]
            drivers_df = pd.DataFrame(g_info["drivers"])
            drivers_df["Label"] = drivers_df["feature"].map(lambda c: FEATURE_LABELS[c][0])
            drivers_df["Linear Direction Hint"] = drivers_df["direction_corr"].map(
                lambda r: "Positive assoc. (+)" if r > 0.15 else ("Negative assoc. (−)" if r < -0.15 else "Non-linear / mixed")
            )
            top_df = drivers_df.head(12).iloc[::-1]

            fig_g = px.bar(
                top_df, x="mean_abs_shap", y="Label", orientation="h",
                color="Linear Direction Hint",
                color_discrete_map={
                    "Positive assoc. (+)": PALETTE["forest"],
                    "Negative assoc. (−)": PALETTE["red"],
                    "Non-linear / mixed": PALETTE["muted"],
                },
                text=top_df["mean_abs_shap"].map(lambda v: f"{v:.2f}"),
            )
            fig_g.update_traces(textposition="outside")
            fig_g.update_layout(
                title=f"Global Drivers — {selected_industry} | {PILLAR_SHORT[g_pillar]} ({g_info['method']}, n={g_info['sample_n']})",
                xaxis_title="Mean |SHAP| (avg. absolute contribution)", yaxis_title="",
                height=420, margin=dict(l=10, r=50, t=50, b=40),
                plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                font=dict(family="Poppins", size=10.5),
            )
            st.plotly_chart(fig_g, use_container_width=True)

            corr_pairs = ind_meta.get("high_corr_pairs", [])
            if corr_pairs:
                pairs_txt = "; ".join([
                    f"{FEATURE_LABELS[d['feat_a']][0]} ↔ {FEATURE_LABELS[d['feat_b']][0]} (|r|={d['abs_corr']:.2f})"
                    for d in corr_pairs[:5]
                ])
                st.caption(
                    f"**Multicollinearity Note (Credit Splitting):** Correlated indicators share SHAP attribution in tree ensembles; "
                    f"interpret correlated clusters collectively. Strongest training pairs: {pairs_txt}."
                )

        with tab_cross:
            hm_pillar = st.selectbox("Select Pillar for Heatmap", metadata["pillars"], format_func=lambda p: PILLAR_SHORT[p], key="hm_p")
            feat_scores = {}
            for ind_n in industries:
                for d in metadata["industries"][ind_n]["global_shap"][hm_pillar]["drivers"]:
                    feat_scores.setdefault(d["feature"], {})[ind_n] = d["mean_abs_shap"]
            all_f_ranked = sorted(feat_scores.keys(), key=lambda c: np.mean(list(feat_scores[c].values())), reverse=True)[:10]
            z_mat = [[feat_scores[f].get(ind_n, np.nan) for ind_n in industries] for f in all_f_ranked]
            y_names = [FEATURE_LABELS[f][0] for f in all_f_ranked]
            x_names = [ind_n.replace(" & ", " &\n") for ind_n in industries]

            fig_hm = go.Figure(go.Heatmap(
                z=z_mat, x=x_names, y=y_names,
                colorscale=[[0.0, "#F3F8F1"], [0.4, "#A7D4B0"], [0.75, "#2E7D52"], [1.0, "#164A2E"]],
                text=[[f"{v:.2f}" if pd.notna(v) else "N/A" for v in row] for row in z_mat],
                texttemplate="%{text}",
                hovertemplate="%{y}<br>%{x}<br>Mean |SHAP| = %{z:.3f}<extra></extra>",
            ))
            fig_hm.update_layout(
                title=f"Cross-Sector Top-10 Drivers — {PILLAR_SHORT[hm_pillar]} (Out-of-Sample Mean |SHAP|)",
                height=430, yaxis=dict(autorange="reversed"),
                margin=dict(l=20, r=20, t=50, b=55),
                font=dict(family="Poppins", size=10.5),
            )
            st.plotly_chart(fig_hm, use_container_width=True)
            st.caption(
                "Note: *Financial Services* uses a smaller sample and 20/25 indicators (depth = 6); "
                "N/A cells mark excluded non-financial accounting ratios."
            )

    # ------------------------------------------------------------------
    # GOVERNANCE FOOTER
    # ------------------------------------------------------------------
    st.divider()
    with st.expander("Data Governance, Methodology & NTPU Licensing Compliance"):
        st.markdown(
            """
            1. **Prediction ≠ Causality:** Random Forest and TreeSHAP reveal historical associations between lagged corporate fundamentals and ESG pillar scores — they do not establish causal policy effects.
            2. **Out-of-Sample Applicability:** Accuracy varies by sector size and structure. Inspect the Sector Applicability Badge and Temporal Robustness column (`Train ≤ 2022 → Test ≥ 2023`) in *Market Overview*.
            3. **Point-in-Time / Leakage Control:** All predictors are lagged 1 year (`t−1 → t`), fiscal year-end consolidated reports only; `1%–99%` Winsorization and scaling are fitted strictly on each training fold.
            4. **Prediction Uncertainty & OOD Alerts:** Every forecast displays both 200-tree ensemble dispersion (`P10–P90`) and out-of-sample residual bands (`±MAE`, empirical `P10–P90`), alongside live OOD alerts for inputs outside training bounds.
            5. **NTPU / TEJ Licensing Compliance:** Raw firm-level TEJ rows, company codes (`COID`), and names are **never** stored in `models/` or displayed publicly. Only aggregate summaries, model weights, and user-provided inputs are processed.
            """
        )
    st.caption(
        f"TAIWAN ESG INTELLIGENCE · Phase 3 Website MVP · Models generated: {metadata.get('generated_at', 'N/A')} · "
        "Quantitative research platform — not investment or management advice."
    )


if __name__ == "__main__":
    main()
