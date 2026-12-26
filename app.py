"""
Interactive Streamlit Prototype for:
"Explicit and Implicit Aspect-Target Classification in Product Reviews:
 Feature Ablation, Cross-Domain Transfer, and Large-Scale Evaluation"

Authors: Nikhil Kumar Singh, Satwik Shaw, Ravikant Raj, Prateek Kumar,
         Parth Rathore, Akash Singh (Faculty Mentor)
Dept. of Computer Science and Engineering (Artificial Intelligence),
Krishna Institute of Engineering & Technology (KIET),
Delhi-NCR, Ghaziabad, Uttar Pradesh, India.
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import custom transformer before unpickling joblib pipelines
from features import (  # noqa: F401
    LexicalMetaExtractor,
    clean_category,
    clean_text,
    compute_meta_dict,
    make_input_df,
)

RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"

st.set_page_config(
    page_title="ACOS Explicit vs. Implicit Aspect Classifier",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean academic styling matching the IEEE paper
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #F4F7FB 0%, #E8EFF8 100%);
        border: 1px solid #C9D8EC;
        border-left: 5px solid #2E5A9E;
        border-radius: 8px;
        padding: 1.05rem 1.35rem;
        margin-bottom: 1.0rem;
    }
    .hero-title {
        font-size: 1.38rem;
        font-weight: 700;
        color: #16315B;
        margin: 0 0 0.25rem 0;
        line-height: 1.25;
    }
    .hero-sub {
        font-size: 0.88rem;
        color: #334155;
        margin: 0;
    }
    .pred-explicit {
        background: #ECFDF5;
        border: 1.5px solid #10B981;
        border-radius: 8px;
        padding: 1rem 1.2rem;
    }
    .pred-implicit {
        background: #FFF7ED;
        border: 1.5px solid #EA580C;
        border-radius: 8px;
        padding: 1rem 1.2rem;
    }
    .metric-note {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: -0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BLUE = "#3B6CB7"
NAVY = "#1E3A6D"
TEAL = "#2F857E"
ORANGE = "#D4883A"
GRAY = "#6B7280"


@st.cache_resource
def load_catalog():
    with open(MODELS_DIR / "catalog.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_results():
    enh = json.load(open(RESULTS_DIR / "enhanced_results.json", encoding="utf-8"))
    bert = json.load(open(RESULTS_DIR / "distilbert_results.json", encoding="utf-8"))
    ls = json.load(open(RESULTS_DIR / "large_scale_250k.json", encoding="utf-8"))
    return enh, bert, ls


@st.cache_resource
def load_pipeline(domain_key: str, sys_key: str, rel_path: str):
    """Load serialized model, or transparently re-fit from data/*.tsv if
    runtime Python/scikit-learn version differs from training environment."""
    try:
        return joblib.load(ROOT / rel_path)
    except Exception:
        from sklearn.linear_model import LogisticRegression, SGDClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.svm import LinearSVC
        from features import build_preprocessor

        prefix = "laptop" if domain_key == "laptop" else "rest16"
        exp_key = "laptop_experiments" if domain_key == "laptop" else "restaurant_experiments"
        rows = []
        with open(DATA_DIR / f"{prefix}_quad_train.tsv", "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                parts = line.split("\t")
                s = clean_text(parts[0])
                for q in parts[1:]:
                    tok = q.strip().split()
                    if len(tok) < 4:
                        continue
                    rows.append({
                        "sentence": s,
                        "category": clean_category(tok[1]),
                        "aspect_type": 0 if tok[0] == "-1,-1" else 1,
                    })
        df_tr = pd.DataFrame(rows)
        enh_meta = json.load(open(RESULTS_DIR / "enhanced_results.json", encoding="utf-8"))
        bp = {
            k.replace("clf__", ""): v
            for k, v in enh_meta[exp_key]["models"][sys_key]["best_params"].items()
        }
        cfg, mname = sys_key.split("+")
        if mname == "LR":
            clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42, **bp)
        elif mname == "LinearSVC":
            clf = LinearSVC(class_weight="balanced", max_iter=5000, random_state=42, **bp)
        else:
            clf = SGDClassifier(class_weight="balanced", max_iter=2000, random_state=42, **bp)
        pipe = Pipeline([("prep", build_preprocessor(cfg)), ("clf", clf)])
        pipe.fit(df_tr, df_tr["aspect_type"].values)
        return pipe


@st.cache_data
def load_cal_probs(domain_key: str):
    npz = np.load(MODELS_DIR / domain_key / "cal_sgd_test_probs.npz")
    return npz["y_true"], npz["p_imp"]


def get_implicit_prob_and_raw(pipe, X: pd.DataFrame):
    clf = pipe.named_steps["clf"]
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba(X)
        idx0 = list(pipe.classes_).index(0)
        p_imp = float(probs[0, idx0])
        return p_imp, p_imp, True
    else:
        score = float(pipe.decision_function(X)[0])  # >0 Explicit, <0 Implicit
        # Logistic squash strictly for visual confidence display (labeled as margin score)
        p_imp_approx = 1.0 / (1.0 + np.exp(score))
        return float(p_imp_approx), score, False


def top_feature_contributions(pipe, X: pd.DataFrame, top_k: int = 8):
    """Exact linear weight × feature value contributions for live explainability."""
    ct = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return []
    Xt = ct.transform(X)
    x_arr = Xt.toarray().ravel() if hasattr(Xt, "toarray") else np.asarray(Xt).ravel()
    coef = clf.coef_.ravel()
    names = []
    for tname, trans, _ in ct.transformers_:
        if tname == "remainder":
            continue
        if tname == "meta":
            from features import META_FEATURE_NAMES
            names.extend([f"meta:{nm}" for nm in META_FEATURE_NAMES])
        else:
            names.extend([f"{tname}:{nm}" for nm in trans.get_feature_names_out()])
    contrib = x_arr * coef
    nz = np.where(np.abs(contrib) > 1e-6)[0]
    if len(nz) == 0:
        return []
    order = nz[np.argsort(np.abs(contrib[nz]))[::-1][:top_k]]
    return [{"Feature": names[i], "Contribution": float(contrib[i])} for i in order]


PRESETS = {
    "laptop": [
        ("Explicit — Keyboard", "The keyboard is comfortable and easy to type on for hours.", "KEYBOARD#GENERAL"),
        ("Implicit — Performance", "Works very fast and never slows down.", "LAPTOP#OPERATION_PERFORMANCE"),
        ("Explicit — Battery", "The battery lasts nearly nine hours on a single charge.", "BATTERY#OPERATION_PERFORMANCE"),
        ("Implicit — Price", "Very cheap for what it does!", "LAPTOP#PRICE"),
    ],
    "restaurant": [
        ("Explicit — Service", "Our server was friendly and attentive all evening.", "SERVICE#GENERAL"),
        ("Implicit — Service", "We waited forty minutes just to get water.", "SERVICE#GENERAL"),
        ("Explicit — Food", "The pasta was fresh and flavorful.", "FOOD#QUALITY"),
        ("Implicit — Ambience", "It was too loud and cramped inside.", "AMBIENCE#GENERAL"),
    ],
}


def main():
    catalog = load_catalog()
    enh, bert, ls = load_results()

    # Hero header
    st.markdown(
        """
        <div class="hero-box">
          <p class="hero-title">Explicit vs. Implicit Aspect-Target Classification in Product Reviews (259,434 Rows)</p>
          <p class="hero-sub">
            Interactive Research Prototype &nbsp;|&nbsp;
            <b>Nikhil Kumar Singh</b>, Satwik Shaw, Ravikant Raj, Prateek Kumar, Parth Rathore,
            Akash Singh <i>(Faculty Mentor)</i> &nbsp;|&nbsp;
            <i>Dept. of CSE (AI), Krishna Institute of Engineering &amp; Technology (KIET), Delhi-NCR, Ghaziabad, UP, India</i>
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar controls
    st.sidebar.header("Model Settings")
    domain_label = st.sidebar.radio(
        "Dataset Domain",
        ["Laptop-ACOS", "Restaurant-ACOS"],
        index=0,
    )
    domain_key = "laptop" if domain_label.startswith("Laptop") else "restaurant"
    dom_cat = catalog[domain_key]

    sys_keys = list(dom_cat["models"].keys())
    selected_sys = st.sidebar.selectbox(
        "Classifier & Feature Set",
        sys_keys,
        format_func=lambda k: dom_cat["models"][k]["display_name"],
        index=0,
    )
    sel_meta = dom_cat["models"][selected_sys]["test_metrics"]
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**{domain_label} — {selected_sys} (Test)**")
    st.sidebar.markdown(
        f"""
        <div style="background:#FFFFFF;border:1px solid #D8E2F0;border-radius:8px;padding:0.75rem 0.9rem;font-size:0.86rem;line-height:1.8;">
          <div><b>Accuracy:</b> <span style="float:right;color:#16315B;font-weight:700;">{100*sel_meta['accuracy']:.2f}%</span></div>
          <div><b>Macro F1:</b> <span style="float:right;color:#16315B;font-weight:700;">{sel_meta['macro_f1']:.4f}</span></div>
          <div><b>Implicit F1:</b> <span style="float:right;color:#16315B;font-weight:700;">{sel_meta['implicit_f1']:.4f}</span></div>
          <div><b>PR-AUC (Imp.):</b> <span style="float:right;color:#16315B;font-weight:700;">{sel_meta['pr_auc_implicit']:.4f}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.caption("Tip: Try switching between Config A (Text Only), Config B (Text+Category), and Config D (Fusion+Meta) to compare predictions live.")

    # Main tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Live Predictor",
        "Batch CSV Test",
        "Paper Benchmarks",
        "250k External Study",
        "Calibration & Errors",
        "Architecture & About",
    ])

    # ==================== TAB 1: LIVE PREDICTOR ====================
    with tab1:
        st.subheader(f"Predict Explicit vs. Implicit Aspect ({domain_label})")

        # Preset buttons for smooth teacher demo
        st.caption("Quick demo examples (click to auto-fill):")
        pcols = st.columns(4)
        for i, (label, psent, pcat) in enumerate(PRESETS[domain_key]):
            if pcols[i].button(label, use_container_width=True, key=f"preset_{domain_key}_{i}"):
                st.session_state[f"sent_{domain_key}"] = psent
                st.session_state[f"cat_{domain_key}"] = pcat

        default_sent = PRESETS[domain_key][1][1]
        default_cat = PRESETS[domain_key][1][2]
        if f"sent_{domain_key}" not in st.session_state:
            st.session_state[f"sent_{domain_key}"] = default_sent
        if f"cat_{domain_key}" not in st.session_state:
            st.session_state[f"cat_{domain_key}"] = default_cat

        col_in1, col_in2 = st.columns([2.2, 1.0])
        with col_in1:
            sentence = st.text_area(
                "Review Sentence",
                key=f"sent_{domain_key}",
                height=88,
                placeholder="Type any product or restaurant review sentence...",
            )
        with col_in2:
            cats = dom_cat["categories"]
            cat_idx = cats.index(st.session_state[f"cat_{domain_key}"]) if st.session_state[f"cat_{domain_key}"] in cats else 0
            category = st.selectbox(
                "Aspect Category",
                cats,
                index=cat_idx,
                help="Ignored automatically when using Config A (Text Only).",
            )
            custom_cat = st.text_input("Or custom category (optional)", value="", placeholder="e.g., BATTERY#PRICE")
            active_cat = custom_cat.strip() if custom_cat.strip() else category

        if st.button("Classify Aspect Type", type="primary"):
            if not sentence.strip():
                st.warning("Please enter a review sentence first.")
            else:
                pipe = load_pipeline(domain_key, selected_sys, dom_cat["models"][selected_sys]["file"])
                X_one = make_input_df(sentence, active_cat)
                pred_cls = int(pipe.predict(X_one)[0])  # 0=Implicit, 1=Explicit
                p_imp, raw_score, is_prob = get_implicit_prob_and_raw(pipe, X_one)
                p_exp = 1.0 - p_imp

                res_col1, res_col2 = st.columns([1.1, 1.2])
                with res_col1:
                    if pred_cls == 1:
                        st.markdown(
                            f"""<div class="pred-explicit">
                            <div style="font-size:0.82rem;color:#065F46;font-weight:600;">PREDICTED ASPECT TYPE</div>
                            <div style="font-size:1.65rem;font-weight:700;color:#047857;">EXPLICIT (1)</div>
                            <div style="font-size:0.86rem;color:#064E3B;margin-top:0.2rem;">
                            Target aspect appears directly in the sentence wording.</div>
                            </div>""",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"""<div class="pred-implicit">
                            <div style="font-size:0.82rem;color:#9A3412;font-weight:600;">PREDICTED ASPECT TYPE</div>
                            <div style="font-size:1.65rem;font-weight:700;color:#C2410C;">IMPLICIT (0)</div>
                            <div style="font-size:0.86rem;color:#7C2D12;margin-top:0.2rem;">
                            Target aspect is inferred from context rather than named directly.</div>
                            </div>""",
                            unsafe_allow_html=True,
                        )

                    st.write("")
                    st.write(f"**Explicit Probability / Score:** `{p_exp*100:.1f}%`")
                    st.progress(min(max(p_exp, 0.0), 1.0))
                    st.write(f"**Implicit Probability / Score:** `{p_imp*100:.1f}%`")
                    st.progress(min(max(p_imp, 0.0), 1.0))
                    if not is_prob:
                        st.caption(f"LinearSVC margin = `{raw_score:+.3f}` (positive → Explicit, negative → Implicit); percentages use logistic scaling.")

                with res_col2:
                    st.markdown("**Top Contributing Features (Live Explanation)**")
                    contribs = top_feature_contributions(pipe, X_one, top_k=10)
                    if contribs:
                        cdf = pd.DataFrame(contribs).iloc[::-1]
                        fig, ax = plt.subplots(figsize=(4.8, 2.95))
                        colors_b = [ORANGE if v < 0 else BLUE for v in cdf["Contribution"]]
                        ax.barh(cdf["Feature"], cdf["Contribution"], color=colors_b, height=0.65)
                        ax.axvline(0, color="#1F2937", linewidth=0.9)
                        ax.set_xlabel("Weight × Feature Value (← Implicit | Explicit →)", fontsize=8.2)
                        ax.tick_params(labelsize=7.6)
                        ax.grid(axis="x", color="#E2E8F0", linewidth=0.5)
                        ax.set_axisbelow(True)
                        fig.tight_layout()
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    else:
                        st.info("No overlapping vocabulary features found for this input.")

                with st.expander("View Cleaned Input & 14 Extracted Structural Features (Config D)"):
                    sc = clean_text(sentence)
                    cc = clean_category(active_cat)
                    st.write(f"**Cleaned sentence:** `{sc}`")
                    st.write(f"**Cleaned category:** `{cc}`")
                    meta_d = compute_meta_dict(sc, cc)
                    mdf = pd.DataFrame([{"Feature": k, "Value": round(v, 4)} for k, v in meta_d.items()])
                    st.dataframe(mdf, hide_index=True, use_container_width=True)

                # Side-by-side comparison across A, B, D
                st.markdown("**Compare Across Feature Configurations (Same Input)**")
                cmp_rows = []
                for k in ["A+LinearSVC", "B+LinearSVC", "D+LinearSVC", "D+LR", "D+SGD"]:
                    pm = load_pipeline(domain_key, k, dom_cat["models"][k]["file"])
                    pc = int(pm.predict(X_one)[0])
                    pi, _, _ = get_implicit_prob_and_raw(pm, X_one)
                    cmp_rows.append({
                        "Model": k,
                        "Config": dom_cat["models"][k]["config"],
                        "Prediction": "Explicit (1)" if pc == 1 else "Implicit (0)",
                        "P(Implicit)": f"{100*pi:.1f}%",
                        "P(Explicit)": f"{100*(1-pi):.1f}%",
                    })
                st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, use_container_width=True)

    # ==================== TAB 2: BATCH CSV ====================
    with tab2:
        st.subheader(f"Batch Prediction on CSV ({domain_label} — {selected_sys})")
        st.write("Upload a CSV with columns `sentence` and `category` (optional `true_label`), or test directly on the built-in sample batch from the ACOS test split.")

        sample_path = DATA_DIR / f"sample_{domain_key}_batch.csv"
        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
        use_sample = st.checkbox("Use built-in 15-row ACOS test sample", value=(uploaded is None))

        df_batch = None
        if uploaded is not None:
            df_batch = pd.read_csv(uploaded)
        elif use_sample and sample_path.exists():
            df_batch = pd.read_csv(sample_path)

        if df_batch is not None:
            if not {"sentence", "category"}.issubset(df_batch.columns):
                st.error("CSV must contain at least `sentence` and `category` columns.")
            else:
                pipe = load_pipeline(domain_key, selected_sys, dom_cat["models"][selected_sys]["file"])
                X_b = pd.DataFrame({
                    "sentence": df_batch["sentence"].astype(str).map(clean_text),
                    "category": df_batch["category"].astype(str).map(clean_category),
                })
                preds = pipe.predict(X_b)
                out_df = df_batch.copy()
                out_df["predicted_label"] = np.where(preds == 1, "Explicit", "Implicit")
                if hasattr(pipe.named_steps["clf"], "predict_proba"):
                    p_imp = pipe.predict_proba(X_b)[:, list(pipe.named_steps["clf"].classes_).index(0)]
                    out_df["prob_implicit"] = np.round(p_imp, 3)

                b1, b2, b3 = st.columns(3)
                b1.metric("Total Rows", len(out_df))
                b2.metric("Predicted Explicit", int((preds == 1).sum()))
                b3.metric("Predicted Implicit", int((preds == 0).sum()))
                if "true_label" in out_df.columns:
                    matches = (out_df["true_label"].str.strip().str.lower() == out_df["predicted_label"].str.lower()).mean()
                    st.success(f"Sample batch accuracy vs. ground truth: **{100*matches:.1f}%** ({int(matches*len(out_df))}/{len(out_df)} correct)")

                st.dataframe(out_df, use_container_width=True, hide_index=True)
                csv_bytes = out_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Predictions CSV",
                    data=csv_bytes,
                    file_name=f"{domain_key}_{selected_sys.replace('+', '_')}_predictions.csv",
                    mime="text/csv",
                )

    # ==================== TAB 3: PAPER BENCHMARKS ====================
    with tab3:
        st.subheader("Verified Benchmark Results (From Enhanced Experiments)")
        exp_key = "laptop_experiments" if domain_key == "laptop" else "restaurant_experiments"
        exp = enh[exp_key]
        bdom = bert["domains"][domain_key]

        rows = []
        for k, r in exp["models"].items():
            t = r["test"]
            rows.append({
                "System": k,
                "Config": r["config"],
                "CV5-Strat": round(r["cv5_strat_macro_f1_mean"], 4),
                "CV5-Group": round(r["cv5_group_macro_f1_mean"], 4),
                "Test Acc %": round(100 * t["accuracy"], 2),
                "Macro F1": round(t["macro_f1"], 4),
                "Implicit F1": round(t["implicit_f1"], 4),
                "PR-AUC (Imp.)": round(t["pr_auc_implicit"], 4),
            })
        for bk, r in bdom.items():
            t = r["test"]
            rows.append({
                "System": bk,
                "Config": "DistilBERT",
                "CV5-Strat": None,
                "CV5-Group": None,
                "Test Acc %": round(100 * t["accuracy"], 2),
                "Macro F1": round(t["macro_f1"], 4),
                "Implicit F1": round(t["implicit_f1"], 4),
                "PR-AUC (Imp.)": round(t["pr_auc_implicit"], 4),
            })
        st.dataframe(pd.DataFrame(rows).sort_values("Macro F1", ascending=False), hide_index=True, use_container_width=True)

        fc1, fc2 = st.columns(2)
        with fc1:
            fig_ab = FIG_DIR / ("c_fig2_laptop_ablation.png" if domain_key == "laptop" else "c_fig3_rest_ablation.png")
            if fig_ab.exists():
                st.image(str(fig_ab), caption=f"{domain_label}: Test Macro F1 Comparison", use_container_width=True)
        with fc2:
            fig_cv = FIG_DIR / "c_fig4_cv_grouped.png"
            if fig_cv.exists():
                st.image(str(fig_cv), caption="Random Stratified vs. Sentence-Grouped 5-Fold CV", use_container_width=True)

        st.markdown("### Exact Two-Sided McNemar Tests")
        mc_rows = []
        for k in ["A+LinearSVC_vs_B+LinearSVC", "A+LinearSVC_vs_D+LinearSVC", "B+LinearSVC_vs_D+LinearSVC", "B+LR_vs_D+LR", "C+LinearSVC_vs_B+LinearSVC", "B+MNB_vs_B+CNB"]:
            lv = enh["laptop_experiments"]["mcnemar_tests"][k]
            rv = enh["restaurant_experiments"]["mcnemar_tests"][k]
            mc_rows.append({
                "Comparison": k.replace("_vs_", " vs. "),
                "Laptop n01/n10": f"{lv['n01_b_better']}/{lv['n10_a_better']}",
                "Laptop p": "<0.0001" if lv["p_exact"] < 1e-4 else f"{lv['p_exact']:.4f}",
                "Rest. n01/n10": f"{rv['n01_b_better']}/{rv['n10_a_better']}",
                "Rest. p": "<0.0001" if rv["p_exact"] < 1e-4 else f"{rv['p_exact']:.4f}",
            })
        st.dataframe(pd.DataFrame(mc_rows), hide_index=True, use_container_width=True)

        st.markdown("### Cross-Domain Zero-Shot & Combined Training (Macro F1)")
        cd_rows = []
        for sn in ["Laptop->Restaurant", "Restaurant->Laptop", "Combined->Laptop", "Combined->Restaurant"]:
            row = {"Scenario": sn.replace("->", " → ")}
            for c in ["A+LR", "A+LinearSVC", "B+LR", "B+LinearSVC", "D+LR", "D+LinearSVC"]:
                row[c] = round(enh["cross_domain"][c][sn]["macro_f1"], 4)
            cd_rows.append(row)
        st.dataframe(pd.DataFrame(cd_rows), hide_index=True, use_container_width=True)
        if (FIG_DIR / "c_fig9_cross_and_weights.png").exists():
            st.image(str(FIG_DIR / "c_fig9_cross_and_weights.png"), caption="Cross-Domain Transfer Heatmap & Top Laptop B+LinearSVC Feature Weights", use_container_width=True)

    # ==================== TAB 4: 250K EXTERNAL STUDY ====================
    with tab4:
        st.subheader("Large-Scale External Study — 250,000 Real Reviews (Total Study: 259,434 Rows)")
        st.info(
            "**Honest Evaluation Note:** External Amazon Polarity (200,000) and Yelp Review Full (50,000) reviews "
            "carry polarity / star ratings only — **no gold explicit/implicit ACOS labels**. Therefore, **no "
            "ground-truth accuracy is claimed** on them; we evaluate CPU throughput, rating/length implicitness "
            "shifts, confidence concentration, and inter-model agreement (Cohen's κ)."
        )
        amz = ls["amazon_200k"]
        ylp = ls["yelp_50k"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Study Rows", "259,434", "9,434 gold + 250k ext.")
        m2.metric("Peak CPU Speed (Yelp)", f"{ylp['models']['A+LinearSVC']['throughput_per_sec']:,.0f}/s", "A+LinearSVC (0.96s)")
        m3.metric("D+LR vs D+SVC (Amz)", f"{amz['agreement']['D+LinearSVC_vs_D+LR']['agree_pct']:.2f}%", f"κ = {amz['agreement']['D+LinearSVC_vs_D+LR']['cohen_kappa']:.3f}")
        m4.metric("D+LR vs D+SVC (Yelp)", f"{ylp['agreement']['D+LinearSVC_vs_D+LR']['agree_pct']:.2f}%", f"κ = {ylp['agreement']['D+LinearSVC_vs_D+LR']['cohen_kappa']:.3f}")

        st.markdown("### Table III: 250,000-Row CPU Speed, Prevalence & Agreement")
        ls_rows = []
        for corp_lbl, blk in [("Amazon 200k", amz), ("Yelp 50k", ylp)]:
            for mk, mlbl in [
                ("A+LinearSVC", "A+LinearSVC (Text)"),
                ("B+LinearSVC", "B+LinearSVC (T+C)"),
                ("D+LinearSVC", "D+LinearSVC (Fusion)"),
                ("D+LR", "D+LR (Fusion)"),
                ("D+SGD", "D+SGD (Dev-Best)"),
            ]:
                mr = blk["models"][mk]
                ag_key = f"{mk}_vs_D+LR" if mk != "D+LR" else None
                if mk == "D+SGD":
                    ag_key = "D+LR_vs_D+SGD"
                if mk == "D+LR":
                    ag_txt = "Reference (100%)"
                elif ag_key in blk["agreement"]:
                    ag = blk["agreement"][ag_key]
                    ag_txt = f"{ag['agree_pct']:.2f}% (κ={ag['cohen_kappa']:.3f})"
                else:
                    ag_txt = "—"
                ls_rows.append({
                    "Corpus (N)": corp_lbl,
                    "Model": mlbl,
                    "Time (s)": round(mr["total_sec"], 2),
                    "Throughput (rev/s)": f"{mr['throughput_per_sec']:,.0f}/s",
                    "ms / Review": round(mr["ms_per_review"], 4),
                    "Pred. Implicit %": f"{mr['pred_implicit_pct']:.2f}%",
                    "D+LR Agreement (κ)": ag_txt,
                })
        st.dataframe(pd.DataFrame(ls_rows), hide_index=True, use_container_width=True)

        if (FIG_DIR / "hd_fig2_key_results.png").exists():
            st.image(
                str(FIG_DIR / "hd_fig2_key_results.png"),
                caption="Paper Fig. 2: Gold Test Macro F1 (a–b), Yelp 50k Star-Rating Implicit Rate (c), and Amazon 200k CPU Throughput (d)",
                use_container_width=True,
            )

        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("#### Amazon 200k: Polarity & Length Slices")
            az_s = []
            for lbl, src in [
                ("Negative (0)", amz["by_rating"]["Negative"]),
                ("Positive (1)", amz["by_rating"]["Positive"]),
                ("Short (≤15w)", amz["by_length"]["Short (<=15w)"]),
                ("Medium (16–45w)", amz["by_length"]["Medium (16-45w)"]),
                ("Long (>45w)", amz["by_length"]["Long (>45w)"]),
            ]:
                az_s.append({
                    "Slice": lbl,
                    "Count": f"{src['count']:,}",
                    "A+SVC Imp%": f"{src['A_SVC_imp_pct']:.2f}%",
                    "D+LR Imp%": f"{src['D_LR_imp_pct']:.2f}%",
                })
            st.dataframe(pd.DataFrame(az_s), hide_index=True, use_container_width=True)
            st.caption(
                f"D+LR confidence: **{amz['dlr_prob_implicit_hist']['high_conf_pct']:.2f}%** high-confidence (≤0.2 or ≥0.8), "
                f"**{amz['dlr_prob_implicit_hist']['uncertain_pct']:.2f}%** uncertain (0.4–0.6)."
            )
        with sc2:
            st.markdown("#### Yelp 50k: Star-Rating & Length Slices")
            yp_s = []
            for sr in ["1-Star", "2-Star", "3-Star", "4-Star", "5-Star"]:
                src = ylp["by_rating"][sr]
                yp_s.append({
                    "Slice": sr,
                    "Count": f"{src['count']:,}",
                    "A+SVC Imp%": f"{src['A_SVC_imp_pct']:.2f}%",
                    "D+LR Imp%": f"{src['D_LR_imp_pct']:.2f}%",
                })
            for lk, lbl in [("Short (<=15w)", "Short (≤15w)"), ("Medium (16-45w)", "Medium (16–45w)"), ("Long (>45w)", "Long (>45w)")]:
                src = ylp["by_length"][lk]
                yp_s.append({
                    "Slice": lbl,
                    "Count": f"{src['count']:,}",
                    "A+SVC Imp%": f"{src['A_SVC_imp_pct']:.2f}%",
                    "D+LR Imp%": f"{src['D_LR_imp_pct']:.2f}%",
                })
            st.dataframe(pd.DataFrame(yp_s), hide_index=True, use_container_width=True)
            st.caption(
                f"1-Star complaints show higher implicitness than 4-Star praise (+11.82 pts A+SVC). "
                f"D+LR confidence: **{ylp['dlr_prob_implicit_hist']['high_conf_pct']:.2f}%** high-confidence."
            )

    # ==================== TAB 5: CALIBRATION & ERRORS ====================
    with tab5:
        st.subheader(f"Live Threshold Tuning Lab ({domain_label} — Calibrated D+SGD)")
        y_true, p_imp = load_cal_probs(domain_key)
        opt_t = enh["laptop_experiments" if domain_key == "laptop" else "restaurant_experiments"]["calibrated_thresholding"]["optimal_dev_threshold"]

        th = st.slider(
            "Implicit Probability Decision Threshold (τ) — lower τ catches more Implicit aspects",
            min_value=0.10, max_value=0.85, value=float(opt_t), step=0.01,
        )
        y_pred = np.where(p_imp >= th, 0, 1)
        acc = accuracy_score(y_true, y_pred)
        mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        p_c, r_c, f_c, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Accuracy", f"{100*acc:.2f}%")
        k2.metric("Macro F1", f"{mf1:.4f}")
        k3.metric("Implicit Recall", f"{100*r_c[0]:.1f}%")
        k4.metric("Implicit F1", f"{f_c[0]:.4f}")
        st.caption(f"Paper dev-tuned optimal threshold for {domain_label}: **τ* = {opt_t:.2f}** (default cutoff is 0.50).")

        cc1, cc2 = st.columns(2)
        with cc1:
            fig, ax = plt.subplots(figsize=(3.8, 3.0))
            im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.05)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred. Implicit", "Pred. Explicit"], fontsize=8.5)
            ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual Implicit", "Actual Explicit"], fontsize=8.5)
            for i in range(2):
                for j in range(2):
                    pct = 100.0 * cm[i, j] / cm[i].sum()
                    ax.text(j, i, f"{cm[i,j]}\n({pct:.1f}%)", ha="center", va="center",
                            fontsize=10.5, fontweight="bold",
                            color="white" if cm[i, j] > cm.max() * 0.55 else "#111827")
            ax.set_title(f"Live Confusion Matrix (τ = {th:.2f})", fontsize=9.8)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with cc2:
            cat_fig = FIG_DIR / ("c_fig8_cat_laptop.png" if domain_key == "laptop" else "c_fig8b_cat_rest.png")
            if cat_fig.exists():
                st.image(str(cat_fig), caption=f"{domain_label}: Category Error Rates with Wilson 95% CIs", use_container_width=True)

        st.markdown("### Sample High-Confidence Test Failures")
        exp = enh["laptop_experiments" if domain_key == "laptop" else "restaurant_experiments"]
        err_rows = []
        for ex in exp["error_examples"]["implicit_predicted_explicit"][:3]:
            err_rows.append({"Error Type": "Implicit → Explicit", "Category": ex["category"], "Sentence": ex["sentence"]})
        for ex in exp["error_examples"]["explicit_predicted_implicit"][:3]:
            err_rows.append({"Error Type": "Explicit → Implicit", "Category": ex["category"], "Sentence": ex["sentence"]})
        st.dataframe(pd.DataFrame(err_rows), hide_index=True, use_container_width=True)

    # ==================== TAB 6: ARCHITECTURE, AUDIT & ABOUT ====================
    with tab6:
        st.subheader("System Architecture (6-Stage Leak-Free Pipeline)")
        if (FIG_DIR / "hd_arch_diagram.png").exists():
            st.image(
                str(FIG_DIR / "hd_arch_diagram.png"),
                caption="Paper Fig. 1: End-to-End System Architecture (259,434 Rows, Anti-Leakage Firewall, 7 Models, 250k CPU Test & Live App)",
                use_container_width=True,
            )

        st.subheader("Official ACOS Dataset Audit (Tier 1 Gold)")
        arows = []
        for dom_lbl, dk in [("Laptop-ACOS", "laptop"), ("Restaurant-ACOS", "restaurant")]:
            for sp in ["train", "dev", "test"]:
                a = enh["dataset_audit"][dk][sp]
                arows.append({
                    "Dataset": dom_lbl,
                    "Split": sp.title(),
                    "Quads": a["instances"],
                    "Explicit": a["explicit"],
                    "Implicit": f"{a['implicit']} ({a['implicit_pct']}%)",
                    "Unique Sent.": a["unique_sentences"],
                    "Multi-Aspect %": a["multi_aspect_pct"],
                    "Duplicates": a["dup_sent_cat_label"],
                    "Bayes Ceiling %": a["bayes_ceiling_acc"],
                })
        st.dataframe(pd.DataFrame(arows), hide_index=True, use_container_width=True)

        st.markdown(
            """
            ### Research Paper & Team
            - **Title:** *Explicit and Implicit Aspect-Target Classification in Product Reviews: Feature Ablation, Cross-Domain Transfer, and Large-Scale Evaluation*
            - **Authors:** Nikhil Kumar Singh, Satwik Shaw, Ravikant Raj, Prateek Kumar, Parth Rathore, and Akash Singh *(Faculty Mentor)*
            - **Affiliation:** Department of Computer Science and Engineering (Artificial Intelligence), Krishna Institute of Engineering & Technology (KIET), Delhi-NCR, Ghaziabad, Uttar Pradesh, India.
            - **Datasets:** Tier 1 Gold `NUSTM/ACOS` — Laptop-ACOS (5,773 rows) and Restaurant-ACOS (3,661 rows), Cai et al. (ACL 2021); Tier 2 External Unlabeled — Amazon Polarity (200,000 rows) and Yelp Review Full (50,000 rows), Zhang, Zhao & LeCun (NeurIPS 2015). **Total: 259,434 rows.**
            - **Reproducibility:** Fixed `random_state=42`, CPU-only (no GPU), zero aspect/opinion span leakage, pipeline-scoped TF-IDF & scaling.
            - **Acknowledgment:** The authors thank the creators of the public `NUSTM/ACOS` and `Amazon Polarity / Yelp Review Full` benchmark datasets, which enabled all experiments reported in this study.
            """
        )


if __name__ == "__main__":
    main()
