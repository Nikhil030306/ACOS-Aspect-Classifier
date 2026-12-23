"""
Train & serialize lightweight, fast-loading prototype models directly from
the official ACOS splits using the exact tuned hyperparameters recorded in
results/enhanced_results.json.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from features import build_preprocessor, clean_category, clean_text

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42


def load_split(prefix: str, split: str) -> pd.DataFrame:
    rows = []
    with open(DATA_DIR / f"{prefix}_quad_{split}.tsv", "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            raw_sent = parts[0].strip()
            for q in parts[1:]:
                tok = q.strip().split()
                if len(tok) < 4:
                    continue
                rows.append({
                    "raw_sentence": raw_sent,
                    "sentence": clean_text(raw_sent),
                    "category_raw": tok[1],
                    "category": clean_category(tok[1]),
                    "aspect_type": 0 if tok[0] == "-1,-1" else 1,
                })
    return pd.DataFrame(rows)


def make_clf(model_name: str, best_params: dict):
    bp = {k.replace("clf__", ""): v for k, v in best_params.items()}
    if model_name == "LR":
        return LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE, **bp)
    elif model_name == "LinearSVC":
        return LinearSVC(class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE, **bp)
    elif model_name == "SGD":
        return SGDClassifier(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE, **bp)
    raise ValueError(f"Unknown model: {model_name}")


def main():
    meta = json.load(open(RESULTS_DIR / "enhanced_results.json", encoding="utf-8"))
    catalog = {}

    for dom_key, prefix, exp_key in [
        ("laptop", "laptop", "laptop_experiments"),
        ("restaurant", "rest16", "restaurant_experiments"),
    ]:
        df_tr = load_split(prefix, "train")
        df_te = load_split(prefix, "test")
        y_tr = df_tr["aspect_type"].values
        exp = meta[exp_key]

        dom_dir = MODELS_DIR / dom_key
        dom_dir.mkdir(parents=True, exist_ok=True)

        # Save sorted category options
        cats = sorted(df_tr["category_raw"].unique().tolist(),
                      key=lambda c: (-int((df_tr["category_raw"] == c).sum()), c))
        catalog[dom_key] = {"categories": cats, "models": {}}

        specs = [
            ("D+LR", "D", "LR", "Config D: LR (Fusion + Meta — Calibrated Probs)"),
            ("D+SGD", "D", "SGD", "Config D: SGD (Dev-Selected Best)"),
            ("D+LinearSVC", "D", "LinearSVC", "Config D: LinearSVC (Fusion + Meta)"),
            ("B+LinearSVC", "B", "LinearSVC", "Config B: LinearSVC (Text + Category)"),
            ("A+LinearSVC", "A", "LinearSVC", "Config A: LinearSVC (Text Only)"),
        ]

        for sys_key, cfg, mname, display_name in specs:
            bp = exp["models"][sys_key]["best_params"]
            pipe = Pipeline([
                ("prep", build_preprocessor(cfg)),
                ("clf", make_clf(mname, bp)),
            ])
            pipe.fit(df_tr, y_tr)
            out_file = dom_dir / f"{sys_key.replace('+', '_')}.joblib"
            joblib.dump(pipe, out_file, compress=3)
            catalog[dom_key]["models"][sys_key] = {
                "file": f"models/{dom_key}/{out_file.name}",
                "config": cfg,
                "display_name": display_name,
                "test_metrics": exp["models"][sys_key]["test"],
            }
            print(f"Saved {out_file} ({out_file.stat().st_size / 1024:.1f} KB)")

        # Also save Platt-calibrated D+SGD model for live threshold slider
        bp_sgd = exp["models"]["D+SGD"]["best_params"]
        base_sgd = Pipeline([
            ("prep", build_preprocessor("D")),
            ("clf", make_clf("SGD", bp_sgd)),
        ])
        cal_sgd = CalibratedClassifierCV(base_sgd, method="sigmoid", cv=5)
        cal_sgd.fit(df_tr, y_tr)
        te_p_imp = cal_sgd.predict_proba(df_te)[:, list(cal_sgd.classes_).index(0)]
        np.savez_compressed(
            dom_dir / "cal_sgd_test_probs.npz",
            y_true=df_te["aspect_type"].values,
            p_imp=te_p_imp,
        )
        print(f"Saved calibrated test probs for {dom_key}")

    with open(MODELS_DIR / "catalog.json", "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)

    # Create compact sample batch CSV for the Batch Prediction tab
    lap_te = load_split("laptop", "test").head(15)[["raw_sentence", "category_raw", "aspect_type"]].copy()
    lap_te.columns = ["sentence", "category", "true_label_num"]
    lap_te["true_label"] = lap_te["true_label_num"].map({0: "Implicit", 1: "Explicit"})
    lap_te.drop(columns=["true_label_num"]).to_csv(DATA_DIR / "sample_laptop_batch.csv", index=False)

    res_te = load_split("rest16", "test").head(15)[["raw_sentence", "category_raw", "aspect_type"]].copy()
    res_te.columns = ["sentence", "category", "true_label_num"]
    res_te["true_label"] = res_te["true_label_num"].map({0: "Implicit", 1: "Explicit"})
    res_te.drop(columns=["true_label_num"]).to_csv(DATA_DIR / "sample_restaurant_batch.csv", index=False)
    print("Done training prototype models & sample CSVs!")


if __name__ == "__main__":
    main()
