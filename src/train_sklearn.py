"""Train scikit-learn classifiers on frozen MobileNetV3-Small features.

Scaling and hyper-parameter selection use the training and validation splits only;
the official test split is evaluated exactly once for the selected configuration.

Classifiers compared: L2 logistic regression, linear SVM, random forest.
Hyper-parameters are selected by validation macro-F1.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from pet_data import class_names
from utils import (
    FEATURES_DIR,
    METRICS_DIR,
    PRED_DIR,
    RESULTS_DIR,
    TABLES_DIR,
    compute_metrics,
    load_json,
    save_json,
    seed_everything,
)

C_GRID = [1e-3, 1e-2, 1e-1, 1.0]


def candidates(seed: int) -> dict[str, list[tuple[str, object]]]:
    return {
        "logreg": [
            (
                f"C={c}",
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=c, max_iter=2000, random_state=seed),
                ),
            )
            for c in C_GRID
        ],
        "linear_svm": [
            (
                f"C={c}",
                make_pipeline(StandardScaler(), LinearSVC(C=c, max_iter=10000, random_state=seed)),
            )
            for c in C_GRID
        ],
        "random_forest": [
            (
                "500 trees, sqrt features",
                make_pipeline(
                    StandardScaler(),
                    RandomForestClassifier(
                        n_estimators=500, max_features="sqrt", n_jobs=-1, random_state=seed
                    ),
                ),
            )
        ],
    }


def predict_scores(model, X):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        return proba.argmax(1), proba.max(1)
    scores = model.decision_function(X)
    return scores.argmax(1), scores.max(1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", default=None)
    p.add_argument("--classifiers", nargs="+", default=["logreg", "linear_svm", "random_forest"],
                   choices=["logreg", "linear_svm", "random_forest"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    names = class_names(args.data_root)

    feature_file = FEATURES_DIR / "mobilenetv3small_features.npz"
    if not feature_file.exists():
        raise SystemExit(f"{feature_file} not found; run src/extract_features.py first")
    data = np.load(feature_file, allow_pickle=True)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    files_test = data["files_test"]
    extraction_meta = load_json(FEATURES_DIR / "extraction_meta.json")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    summary = []
    for family in args.classifiers:
        options = candidates(args.seed)[family]
        trials = []
        for label, model in options:
            start = time.perf_counter()
            model.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - start
            val_metrics = compute_metrics(y_val, model.predict(X_val), names)
            trials.append(
                {
                    "config": label,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "fit_seconds": fit_seconds,
                }
            )
            print(f"{family:14s} {label:28s} val acc {val_metrics['accuracy']:.4f} "
                  f"macroF1 {val_metrics['macro_f1']:.4f} ({fit_seconds:.1f}s)")

        best = max(trials, key=lambda t: t["val_macro_f1"])
        best_model = dict(options)[best["config"]]

        start = time.perf_counter()
        y_pred, confidence = predict_scores(best_model, X_test)
        predict_seconds = time.perf_counter() - start
        test_metrics = compute_metrics(y_test, y_pred, names)
        train_metrics = compute_metrics(y_train, best_model.predict(X_train), names)

        n_params = None
        if hasattr(best_model[-1], "coef_"):
            n_params = int(best_model[-1].coef_.size + best_model[-1].intercept_.size)

        result = {
            "family": family,
            "selected_config": best["config"],
            "selection_rule": "best validation macro-F1 over the grid",
            "trials": trials,
            "fit_seconds": best["fit_seconds"],
            "predict_seconds": predict_seconds,
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_accuracy": best["val_accuracy"],
            "val_macro_f1": best["val_macro_f1"],
            "test": test_metrics,
            "n_features": int(X_train.shape[1]),
            "model_parameters": n_params,
            "scaler": "StandardScaler fit on training features only (inside the pipeline)",
            "dim_reduction": "none",
            "feature_extractor": extraction_meta["weights"],
            "feature_extraction_seconds": extraction_meta["total_seconds"],
            "n_train": int(len(y_train)),
            "n_val": int(len(y_val)),
            "n_test": int(len(y_test)),
        }
        save_json(result, METRICS_DIR / f"sklearn_{family}.json")

        pd.DataFrame(
            {
                "filename": files_test,
                "label": y_test,
                "prediction": y_pred,
                "confidence": confidence,
                "true_name": [names[i] for i in y_test],
                "pred_name": [names[i] for i in y_pred],
            }
        ).to_csv(PRED_DIR / f"sklearn_{family}_test_predictions.csv", index=False)

        summary.append(
            {
                "approach": family,
                "config": best["config"],
                "classifier_parameters": n_params if n_params is not None else "non-parametric",
                "fit_seconds": best["fit_seconds"],
                "train_accuracy": train_metrics["accuracy"],
                "val_accuracy": best["val_accuracy"],
                "val_macro_f1": best["val_macro_f1"],
                "test_accuracy": test_metrics["accuracy"],
                "test_macro_f1": test_metrics["macro_f1"],
            }
        )
        print(f"  -> test acc {test_metrics['accuracy']:.4f} "
              f"macroF1 {test_metrics['macro_f1']:.4f}")

    pd.DataFrame(summary).to_csv(TABLES_DIR / "sklearn_summary.csv", index=False)


if __name__ == "__main__":
    main()
