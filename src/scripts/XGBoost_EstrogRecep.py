"""
This script aims to train an XGBoost model to predict estrogen receptor status based on metabolomic data. 
The model will be trained using a labeled dataset, and its performance will be evaluated using cross-validation techniques. 
The script includes data preprocessing, model training, hyperparameter tuning, and evaluation metrics to assess the model's 
accuracy and robustness.

COMMAND USED:

    linux_user/Machine_learning_algorithms_RE_state/$ echo '
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1

    /home/pablosm/.conda/envs/sampling_nets/bin/python -u ./src/scripts/XGBoost_EstrogRecep.py
    ' | qsub -N xgboost_ER -cwd -j y -pe smp 16 -l h_vmem=3G -S /bin/bash -o ./logs/training.log
"""

from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, make_scorer, classification_report
from sklearn.feature_selection import SelectPercentile, f_classif, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from functools import partial
from shutil import rmtree
from pathlib import Path
import joblib as jb
import json as js
import pandas as pd
import numpy as np
import os

__author__ = "Pablo Salazar-Méndez"

# Constants
NTHREAD = int(os.environ.get("NSLOTS", 10))
PERCENTILE = 20
SEED = 42

# ============== FUNCTIONS ==============
def generate_df(file_path: list[Path], sep: str = ",", index_col: int | None = None) -> list[pd.DataFrame]:
    if not isinstance(file_path, list):
        raise ValueError("File path must be a list of Path objects.")
    if not all(isinstance(f, Path) for f in file_path):
        raise ValueError("All file paths must be Path objects.")
    if not all(f.is_file() for f in file_path):
        raise FileNotFoundError("One or more input files do not exist.")
    return [pd.read_csv(f, sep=sep, index_col=index_col) for f in file_path]

def generate_np(file_path: list[Path], dtype = np.float64) -> list[np.ndarray]:
    if not isinstance(file_path, list):
        raise ValueError("File path must be a list of Path objects.")
    if not all(isinstance(f, Path) for f in file_path):
        raise ValueError("All file paths must be Path objects.")
    if not all(f.is_file() for f in file_path):
        raise FileNotFoundError("One or more input files do not exist.")
    return [np.loadtxt(f, dtype=dtype) for f in file_path]

def main():
    data = Path("./data")
    results = Path("./results")
    results.mkdir(parents=True, exist_ok=True)

    # FULL DATASET
    F_train, f_test = generate_df([
        Path(data / "EstrogenReceptorStatus_Train.csv"), Path(data / "EstrogenReceptorStatus_Test.csv")
    ], index_col=0)
    y_train, y_test = generate_np([
        Path(data / "EstrogenReceptorStatus_Train_labels.txt"), Path(data / "EstrogenReceptorStatus_Test_labels.txt")
    ])

    selectors = {
        "Full": "passthrough",
        "ANOVA": SelectPercentile(score_func=f_classif, percentile=PERCENTILE),
        "MI": SelectPercentile(score_func=partial(mutual_info_classif, random_state=SEED), percentile=PERCENTILE)
    }

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist", # Faster histogram optimized approximate greedy algorithm (taken from official documentation)
        random_state=SEED,
        n_jobs=1,
        subsample=0.8
    )
    parameters = {
        "n_estimators": [128, 256, 512],
        "learning_rate": [0.025, 0.05, 0.1, 0.2],
        "max_depth": [1, 2, 3],
        "min_child_weight": [1, 5, 10],
        "scale_pos_weight": [1, (y_train == 0).sum() / (y_train == 1).sum()],
        "reg_lambda": [1, 10],
        "gamma": [0, 0.5, 1],
        "colsample_bytree": [0.7, 1.0]
    }
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    scoring = {
        "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
        "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
        "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
        "f1_weighted": make_scorer(f1_score, average="weighted", zero_division=0),
        "precision_weighted": make_scorer(precision_score, average="weighted", zero_division=0),
        "recall_weighted": make_scorer(recall_score, average="weighted", zero_division=0)
    }
    summary = []

    for name, selector in selectors.items():

        print(f"Training XGBoost model on {name} dataset...", flush=True)
        output = results / "xgboost" / name.lower()
        output.mkdir(parents=True, exist_ok=True)

        pipeline = Pipeline(
            [("selection", selector), ("model", model)],
            memory=str(output / "cache") if name == "MI" else None
        )

        grid = GridSearchCV(
            estimator=pipeline,
            param_grid={
                f"model__{key}": values
                for key, values in parameters.items()
            },
            scoring=scoring,
            refit="f1_macro", # Select best hyperparameters by macro F1
            cv=cv,
            n_jobs=NTHREAD,
            pre_dispatch=NTHREAD, # default 2*n_jobs
            verbose=1,
            return_train_score=True
        )

        # Train and select the best model (refit by F1 macro)
        grid.fit(F_train, y_train)
        best_model = grid.best_estimator_

        # Save fitted model
        jb.dump(best_model, output / f"model_{name}.joblib")

        # Save cross-validation results
        pd.DataFrame(grid.cv_results_).to_csv(
            output / f"grid_results_{name}.csv", index=False
        )

        # Save best hyperparameters
        with open(output / f"best_parameters_{name}.json", "w") as f:
            js.dump(grid.best_params_, f, indent=4)

        # CV metrics of the best model
        cv_metrics = {
            f"cv_train_{metric}": grid.cv_results_[f"mean_train_{metric}"][grid.best_index_]
            for metric in scoring
        }
        cv_metrics.update({
            f"cv_{metric}": grid.cv_results_[f"mean_test_{metric}"][grid.best_index_]
            for metric in scoring
        })
        cv_metrics.update({
            f"cv_{metric}_std": grid.cv_results_[f"std_test_{metric}"][grid.best_index_]
            for metric in scoring
        })

        # Evaluate on test data
        y_pred = best_model.predict(f_test)
        y_prob = best_model.predict_proba(f_test)[:, 1]

        pd.DataFrame({
            "split": "Test",
            "sample": f_test.index,
            "y_true": y_test,
            "y_pred": y_pred,
            "y_prob": y_prob
        }).to_csv(output / f"predictions_{name}.csv", index=False)

        metrics = {
            "selection": name,
            "split": "Test",
            **cv_metrics,
            "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
            "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "precision_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob)
        }
        summary.append(metrics)
        print("Test metrics:", flush=True)
        for metric in scoring:
            print(f"  {metric}: {metrics[metric]:.4f}", flush=True)

        # Save classification report
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        report_df = pd.DataFrame(report).T
        report_df.loc["accuracy", ["precision", "recall"]] = np.nan
        report_df.loc["accuracy", "support"] = len(y_test)
        report_df.to_csv(
            output / f"classification_report_{name}_test.csv", index_label="class"
        )
        print(f"\nTest classification report:\n{classification_report(y_test, y_pred, digits=4, zero_division=0)}", flush=True)

        print("Best model CV metrics (train / validation ± std):", flush=True)
        for metric in scoring:
            print(f"  {metric}: {cv_metrics[f'cv_train_{metric}']:.4f} / {cv_metrics[f'cv_{metric}']:.4f} ± {cv_metrics[f'cv_{metric}_std']:.4f}", flush=True)
        print(f"Best parameters: {grid.best_params_}", flush=True)
        print(f"Results saved in {output}", flush=True)

        # Deleting cache directory if it exists
        if (cache_dir := (output / "cache")).is_dir():
            rmtree(cache_dir)
            print(f"Cache directory {cache_dir} deleted.", flush=True)

    # Save global metrics summary
    pd.DataFrame(summary).to_csv(
        results / "xgboost" / "summary_all_models.csv", index=False
    )

if __name__ == "__main__":
    main()
