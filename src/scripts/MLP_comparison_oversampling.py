"""
Train a Multi-Layer Perceptron (MLP) to predict estrogen receptor status
from metabolomic data.

The script uses Pipeline, GridSearchCV, Skorch, and PyTorch.

For each input configuration (Full, ANOVA and MI):
1. Build a preprocessing + MLP pipeline.
2. Evaluate every hyperparameter combination from the grid with 5-fold stratified CV each.
3. Select the combination with the highest mean validation F1-macro.
4. Re-fit that configuration on the complete training set.
5. Evaluate the re-fitted model now on the test set left aside.
"""

# Imports
from sklearn.metrics import (
    classification_report, accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score, confusion_matrix
)
from sklearn.feature_selection import (
    SelectPercentile, f_classif, mutual_info_classif
)
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from functools import partial
from pathlib import Path
from skorch import NeuralNetClassifier
from skorch.callbacks import Callback
from imblearn.over_sampling import ADASYN, BorderlineSMOTE, KMeansSMOTE, SVMSMOTE
from imblearn.pipeline import Pipeline
import argparse as ap
from torch import nn
import torch
import joblib as jb
import pandas as pd
import numpy as np
import json as js
import random

__author__ = "Mateo Jimenez-Sotelo"

# Keep PyTorch training single-process initially to avoid CPU oversubscription
# when GridSearchCV launches several model fits
CV_WORKERS = 40
TORCHTHREADS = 2
RANDOM_STATE = 42

# Early stopping configuration --> whic is hnot itself part of the grid
LOSS_DECIMALS = 2
STABLE_EPOCHS = 2

NAME_RUN = "v5_oversampling"

# ============== FUNCTIONS ==============
def generate_df(file_path: list[Path], sep: str = ",", index_col: int | None = None) -> list[pd.DataFrame]:
    if not isinstance(file_path, list):
        raise ValueError("File path must be a list of Path objects.")
    if not all(isinstance(f, Path) for f in file_path):
        raise ValueError("All file paths must be Path objects.")
    if not all(f.is_file() for f in file_path):
        raise FileNotFoundError("One or more input files do not exist.")
    return [pd.read_csv(f, sep=sep, index_col=index_col) for f in file_path]

def generate_np(file_path: list[Path], dtype = np.float64) -> np.ndarray:
    if not isinstance(file_path, list):
            raise ValueError("File path must be a list of Path objects.")
    if not all(isinstance(f, Path) for f in file_path):
        raise ValueError("All file paths must be Path objects.")
    if not all(f.is_file() for f in file_path):
        raise FileNotFoundError("One or more input files do not exist.")
    return [np.loadtxt(f, dtype=dtype) for f in file_path]


class MLP_1(nn.Module):
    """1 hidden layer-binary MLP to detect wether or not an estrogen activity exists.
    LazyLinear allows to not specify the input dimension, which is inferred at the first forward pass.
    2 output units are used for binary classification, and CrossEntropyLoss is used as the loss function."""

    def __init__(self, hidden_percep: int = 128):
        super().__init__()
        self.capas = nn.Sequential(
            nn.LazyLinear(hidden_percep),
            nn.ReLU(),
            nn.Linear(hidden_percep, 2)
        )

    def forward(self, x):
        # Return logits --> CrossEntropyLoss alredy applies the required log-softmax internally.
        return self.capas(x)

class MLP_2(MLP_1):
    """2 hidden layer"""
    def __init__(self, hidden_percep: int = 128):
        super().__init__(hidden_percep)
        self.capas = nn.Sequential(
            nn.LazyLinear(hidden_percep),
            nn.ReLU(),
            nn.Linear(hidden_percep, hidden_percep // 2),
            nn.ReLU(),
            nn.Linear(hidden_percep // 2, 2)
        )

class MLP_3(MLP_1):
    """3 hidden layer"""

    def __init__(self, hidden_percep: int = 128):
        super().__init__()
        self.capas = nn.Sequential(
            nn.LazyLinear(hidden_percep),
            nn.ReLU(),
            nn.Linear(hidden_percep, hidden_percep // 2),
            nn.ReLU(),
            nn.Linear(hidden_percep // 2, hidden_percep // 4),
            nn.ReLU(),
            nn.Linear(hidden_percep // 4, 2)
        )

class MLP_4(MLP_1):
    """4 hidden layer"""
    def __init__(self, hidden_percep: int = 128):
        super().__init__()
        self.capas = nn.Sequential(
            nn.LazyLinear(hidden_percep),
            nn.ReLU(),
            nn.Linear(hidden_percep, hidden_percep // 2),
            nn.ReLU(),
            nn.Linear(hidden_percep // 2, hidden_percep // 4),
            nn.ReLU(),
            nn.Linear(hidden_percep // 4, hidden_percep // 8),
            nn.ReLU(),
            nn.Linear(hidden_percep // 8, 2),
        )

class MLP_5(MLP_1):
    """5 hidden layer"""
    def __init__(self, hidden_percep: int = 128):
        super().__init__()
        self.capas = nn.Sequential(
            nn.LazyLinear(hidden_percep),
            nn.ReLU(),
            nn.Linear(hidden_percep, hidden_percep // 2),
            nn.ReLU(),
            nn.Linear(hidden_percep // 2, hidden_percep // 4),
            nn.ReLU(),
            nn.Linear(hidden_percep // 4, hidden_percep // 4),
            nn.ReLU(),
            nn.Linear(hidden_percep // 4, hidden_percep // 8),
            nn.ReLU(),
            nn.Linear(hidden_percep // 8, 2)
        )

class MLP_6(MLP_1):
    """6 hidden layer"""
    def __init__(self, hidden_percep: int = 128):
        super().__init__()
        self.capas = nn.Sequential(
            nn.LazyLinear(hidden_percep),
            nn.ReLU(),
            nn.Linear(hidden_percep, hidden_percep // 2),
            nn.ReLU(),
            nn.Linear(hidden_percep // 2, hidden_percep // 4),
            nn.ReLU(),
            nn.Linear(hidden_percep // 4, hidden_percep // 8),
            nn.ReLU(),
            nn.Linear(hidden_percep // 8, hidden_percep // 4),
            nn.ReLU(),
            nn.Linear(hidden_percep // 4, hidden_percep // 8),
            nn.ReLU(),
            nn.Linear(hidden_percep // 8, 2)
        )

# Hyperparameter values --> evaluated by GridSearchCV
# max_epochs is an upper limit: each fit can stop earlier if train_loss 
# stabilizes at the selected decimal precision for 3 consecutive epochs.
PARAMETERS = {
    "module__hidden_percep": [16, 32, 64, 128, 256],
    "module": [MLP_1, MLP_2, MLP_3, MLP_4, MLP_5],
    "lr": [10e-3, 10e-4, 10e-5],
    "batch_size": [8, 16, 32],
    "max_epochs": [200]
}

# Oversampling methods --> evaluated by GridSearchCV
OVERSAMPLING_GRID = [
    # Without oversampling
    {
        "Osampler": ["passthrough"]
    },
    # ADASYN
    {
        "Osampler": [ADASYN(random_state=RANDOM_STATE)],
        "Osampler__n_neighbors": [5, 10]
    },
    # KMeansSMOTE
    {
        "Osampler": [KMeansSMOTE(random_state=RANDOM_STATE)],
        "Osampler__cluster_balance_threshold": [0.05, 0.15],
        "Osampler__k_neighbors": [5, 10]
    },
    # BorderlineSMOTE
    {
        "Osampler": [BorderlineSMOTE(random_state=RANDOM_STATE)],
        "Osampler__kind": ["borderline-1", "borderline-2"],
        "Osampler__k_neighbors": [5, 10]
    },
    # SVMSMOTE
    {
        "Osampler": [SVMSMOTE(random_state=RANDOM_STATE)],
        "Osampler__out_step": [0.3, 0.5],
        "Osampler__k_neighbors": [5, 10]
    }
]


class StableTrainLoss(Callback):
    """Stop when rounded training loss is stable for N (both default set to 3) consecutive epochs."""

    def __init__(self, decimals: int = 3, consecutive: int = 3):
        self.decimals = decimals
        self.consecutive = consecutive

    def initialize(self):
        # Reset callback state whenever Skorch initializes a fresh model
        self.loss_values = []
        return self

    def on_epoch_end(self, net, **kwargs):
        # GridSearchCV already provides the validation fold, so we just have to monitor the training loss....
        current_loss = net.history[-1, "train_loss"]
        # Return early if NaN or infinite encountered
        if current_loss is None or not np.isfinite(current_loss):
            self.loss_values = []
            return

        rounded_loss = round(float(current_loss), self.decimals)
        self.loss_values.append(rounded_loss)

        # Stop when rounded loss is the same for n consecutive epochs, or reach max_epochs
        recent_losses = self.loss_values[-self.consecutive:]
        if (len(recent_losses) == self.consecutive and len(set(recent_losses)) == 1):
            net.stop_training = True

def epoch_count_scorer(estimator, X, y):
    """Return the actual number of epochs used during fittin"""
    return len(estimator.named_steps["model"].history)

def set_reproducibility(seed: int = RANDOM_STATE) -> None:
    """Set random seeds for NumPy, Python, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(TORCHTHREADS)

def validate_data(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: np.ndarray, y_test: np.ndarray) -> None:
    """Only check sample counts, feature order, numeric values and binary labels."""
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train have different numbers of samples.")
    if len(X_test) != len(y_test):
        raise ValueError("X_test and y_test have different numbers of samples.")
    if not X_train.columns.equals(X_test.columns):
        raise ValueError("Train and test feature names/order do not match.")
    if not np.isfinite(X_train.to_numpy(dtype=np.float64)).all():
        raise ValueError("X_train contains NaN or infinite values.")
    if not np.isfinite(X_test.to_numpy(dtype=np.float64)).all():
        raise ValueError("X_test contains NaN or infinite values.")
    if not set(np.unique(y_train)).issubset({0, 1}):
        raise ValueError("y_train must contain only binary labels 0 and 1.")
    if not set(np.unique(y_test)).issubset({0, 1}):
        raise ValueError("y_test must contain only binary labels 0 and 1.")

def predict_and_save_test(best_model, X_test: pd.DataFrame, y_test: np.ndarray, output: Path, name: str) -> dict:
    """Predict on the still unused test set and save requested evaluation files."""
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    # Save the fitted pipeline and the PyTorch state_dict independently
    jb.dump(best_model, Path(output / f"model_{name}.joblib"))
    torch.save(best_model.named_steps["model"].module_.state_dict(), Path(output / f"model_{name}.pt"))

    # Save the selected feature names after the final refit on all training data
    selector = best_model.named_steps["selection"]
    if hasattr(selector, "get_support"): # If the selector has a get_support method
        selected_features = X_test.columns[selector.get_support()]
    else:
        selected_features = X_test.columns
    pd.DataFrame({"metabolite": selected_features}).to_csv(
        Path(output / f"selected_features_{name}.csv"), index=False
    )

    # Save sample-level predictions and probabilities
    pd.DataFrame({
        "sample": X_test.index,
        "y_true": y_test,
        "y_pred": y_pred,
        "y_prob_class_1": y_prob,
    }).to_csv(Path(output / f"predictions_{name}.csv"), index=False)

    # Save the classification report by class
    report = classification_report(y_test, y_pred, labels=[0, 1], output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(Path(output / f"classification_report_{name}.csv"))

    # Save raw and normalized by row confusion matrices
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    cm_normalized = confusion_matrix(y_test, y_pred, labels=[0, 1], normalize="true")

    pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"], ).to_csv(Path(output / f"confusion_matrix_{name}.csv"))
    pd.DataFrame(cm_normalized, index=["true_0", "true_1"], columns=["pred_0", "pred_1"]).to_csv(output / f"confusion_matrix_normalized_{name}.csv")

    # Report all six metrics (macro and weighted versions of f1, recision and recall)
    # Also AUROC for reference
    metrics = {
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),

        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),

        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    with open(output / f"metrics_{name}.json", "w") as f:
        js.dump(metrics, f, indent=2)

    # Save the training history (loss and metrics per epoch)
    history = best_model.named_steps["model"].history
    pd.DataFrame(list(history)).to_csv(output / f"training_history_{name}.csv", index=False)

    return metrics

def serialize_params(params: dict) -> dict:
    return {
        key: (
            value.__name__ if isinstance(value, type)
            else value.__class__.__name__ if hasattr(value, "get_params")
            else value
        )
        for key, value in params.items()
    }

def main():
    data = Path("./data")
    data.mkdir(parents=True, exist_ok=True)
    results = Path("./results/MLP") / f"MLP_comparison_{NAME_RUN}"
    results.mkdir(parents=True, exist_ok=True)

    # Load the original train/test feature matrices and positional labels.
    F_train, f_test = generate_df([
        Path(data / "EstrogenReceptorStatus_Train.csv"), Path(data / "EstrogenReceptorStatus_Test.csv")
    ], index_col=0)
    y_train, y_test = generate_np([
        Path(data / "EstrogenReceptorStatus_Train_labels.txt"), Path(data / "EstrogenReceptorStatus_Test_labels.txt"),
    ], dtype=np.int64)

    validate_data(F_train, f_test, y_train, y_test)

    # Explicitly cast feature matrixes to float32 for PyTorch while preserving sample IDs.
    F_train = F_train.astype(np.float32)
    f_test = f_test.astype(np.float32)

    print("Training dimensions:", F_train.shape)
    print("Test dimensions:", f_test.shape)
    print("Training class counts:", pd.Series(y_train).value_counts().to_dict())
    print("Test class counts:", pd.Series(y_test).value_counts().to_dict())

    # Define the feature selection alternatives used within the project.
    selectors = {
        "Full": "passthrough",
        "ANOVA": SelectPercentile(score_func=f_classif, percentile=20),
        "MI": SelectPercentile(score_func=partial(mutual_info_classif, random_state=RANDOM_STATE), percentile=20)
    }

    # Build the Skorch estimator around the PyTorch MLP.
    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print("Device available for training:", device)

    model = NeuralNetClassifier(
        module=MLP_1, module__hidden_percep=128,
        criterion=nn.CrossEntropyLoss,
        optimizer=torch.optim.Adam,
        lr=10e-4,
        batch_size=16,
        max_epochs=200,
        train_split=None,
        iterator_train__shuffle=True,
        callbacks=[("stable_train_loss", StableTrainLoss(decimals=LOSS_DECIMALS, consecutive=STABLE_EPOCHS))],
        device=device,
        verbose=0 # Set to 1 for per-epoch training output, 0 for silent
    )

    # Define the cross-validation strategy
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # F1-macro selects the best parameter combination --> Other metrics are stored at the same time for comparison table.
    scoring = {
        "f1_macro": "f1_macro",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_weighted": "f1_weighted",
        "precision_weighted": "precision_weighted",
        "recall_weighted": "recall_weighted",
        "epochs_run": epoch_count_scorer
    }

    summary_rows = []

    for name, selector in selectors.items():
        print(f"\nTraining MLP model on {name} dataset...")
        output = results / "neural_network" / name.lower()
        output.mkdir(parents=True, exist_ok=True)

        # inside each CV training fold to avoid information leakage
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("selection", selector),
            ("Osampler", "passthrough"), # This will be replaced by the oversampling method during GridSearchCV
            ("model", model),
        ])

# ==== GridSearchCV evaluates --> every combination on the same five folds ====

        # Gets highest mean F1-macro across folds --> refits that combination on the complete training set
        # Combine MLP and oversampling hyperparameters
        model_parameters = {
            f"model__{key}": values
            for key, values in PARAMETERS.items()
        }

        param_grid = [
            {
                **oversampling_params, **model_parameters
            }
            for oversampling_params in OVERSAMPLING_GRID
        ]

        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring=scoring,
            refit="f1_macro",
            cv=cv,
            n_jobs=CV_WORKERS,
            pre_dispatch="2*n_jobs",
            verbose=1,
            return_train_score=True,
            error_score=np.nan
        )

# ==== Train and select the best model using training data only ====
        set_reproducibility(RANDOM_STATE)
        grid.fit(F_train, y_train)
        best_params = serialize_params(grid.best_params_)
        best_model = grid.best_estimator_

        # Save complete CV table --> including score from every fold, mean/std metrics, fit times and parameter combinations
        cv_results = pd.DataFrame(grid.cv_results_)
        cv_results.to_csv(output / f"grid_results_{name}.csv", index=False)


        # Architecture name for easier comparison across different MLP classes
        cv_results["architecture"] = (
            cv_results["param_model__module"].apply(lambda model_class: model_class.__name__)
        )
        # Summary of the best performance for each architecture
        architecture_summary = (
            cv_results.groupby("architecture")["mean_test_f1_macro"].max().sort_values(ascending=False)
        )
        architecture_summary.to_csv(output / f"architecture_comparison_{name}.csv")

        # Save best hyperparameters and the mean CV F1-macro used for selection.
        with open(output / f"best_parameters_{name}.json", "w") as f:
            js.dump({
                "parameters": best_params,
                "cv_mean_f1_macro": float(grid.best_score_),
                "refit_epochs": len(best_model.named_steps["model"].history),
                "cv_mean_epochs": float(grid.cv_results_["mean_test_epochs_run"][grid.best_index_]),
                "cv_std_epochs": float(grid.cv_results_["std_test_epochs_run"][grid.best_index_]),
                "early_stopping": {
                    "monitor": "train_loss",
                    "decimals": LOSS_DECIMALS,
                    "consecutive_epochs": STABLE_EPOCHS
                }
            }, f, indent=2)

        # Predict on unused test data (y_test) using the fitted best pipeline
        metrics = predict_and_save_test(best_model=best_model, X_test=f_test, y_test=y_test, output=output, name=name)

        # Save the CV means for all metrics in a summary table
        best_index = grid.best_index_
        summary_row = {
            "input": name,
            "best_cv_f1_macro": float(grid.cv_results_["mean_test_f1_macro"][best_index]),
            "std_cv_f1_macro": float(grid.cv_results_["std_test_f1_macro"][best_index]),
            "mean_train_f1_macro": float(grid.cv_results_["mean_train_f1_macro"][best_index]),
            "mean_cv_precision_macro": float(grid.cv_results_["mean_test_precision_macro"][best_index]),
            "mean_cv_recall_macro": float(grid.cv_results_["mean_test_recall_macro"][best_index]),
            "mean_cv_f1_weighted": float(grid.cv_results_["mean_test_f1_weighted"][best_index]),
            "mean_cv_precision_weighted": float(grid.cv_results_["mean_test_precision_weighted"][best_index]),
            "mean_cv_recall_weighted": float(grid.cv_results_["mean_test_recall_weighted"][best_index]),
            "mean_cv_epochs": float(grid.cv_results_["mean_test_epochs_run"][best_index]),
            "std_cv_epochs": float(grid.cv_results_["std_test_epochs_run"][best_index]),
            "refit_epochs": len(best_model.named_steps["model"].history),
            "best_parameters": js.dumps(best_params),
            "test_f1_macro": float(metrics["f1_macro"])
        }
        summary_rows.append(summary_row)

        print(f"Best parameters: {grid.best_params_}")
        print(f"Best CV F1 macro: {grid.best_score_:.4f}")
        print(f"Test F1 macro: {metrics['f1_macro']:.4f}")
        print(f"Results saved in {output}")

    # Save the summary table comparing the best CV configuration from every input type:
    summary = pd.DataFrame(summary_rows).sort_values("best_cv_f1_macro", ascending=False)
    summary.to_csv(results / "neural_network" / "MLP_final_comparison.csv", index=False)
    print("\nFinal comparison:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
