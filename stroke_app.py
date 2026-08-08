import argparse
import os
import sys
import textwrap
import subprocess
from pathlib import Path
from typing import Tuple, List

# Fix joblib warning about physical cores detection on Windows
# Set to None to use all available logical cores (default behavior)
if "LOKY_MAX_CPU_COUNT" not in os.environ:
    os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 1)

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from joblib import dump, load
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE


def _import_xgb():
    try:
        from xgboost import XGBClassifier
        return XGBClassifier
    except Exception as e:
        print("XGBoost not available. Install with: pip install xgboost")
        raise e


# Root everything under C:/PROJECT
ROOT = Path("C:/PROJECT")
ROOT.mkdir(parents=True, exist_ok=True)

DATA_DIR = ROOT / "data"
RAW_FILE = DATA_DIR / "healthcare-dataset-stroke-data.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
NEIGHBORS_PATH = ARTIFACTS_DIR / "neighbors.joblib"
FEATURE_FRAME_PATH = ARTIFACTS_DIR / "train_features.csv"
THRESHOLD_PATH = ARTIFACTS_DIR / "threshold.txt"

KAGGLE_DATASET = "fedesoriano/stroke-prediction-dataset"
KAGGLE_FILE = "healthcare-dataset-stroke-data.csv"


def download_from_kaggle() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_FILE.exists():
        print(f"Dataset already exists at {RAW_FILE}")
        return
    if not (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")):
        print(
            textwrap.dedent(
                """
                Kaggle API credentials not found.
                Set them in your environment before running:
                    PowerShell:
                      $env:KAGGLE_USERNAME="your_username"
                      $env:KAGGLE_KEY="your_key"
                """
            ).strip()
        )
        sys.exit(1)
    print("Downloading dataset from Kaggle...")
    base_args = ["datasets", "download", "-d", KAGGLE_DATASET, "-p", str(DATA_DIR), "-f", KAGGLE_FILE, "-q"]

    # Try multiple strategies for invoking Kaggle CLI
    tried = []
    success = False

    # 1) Use kaggle.exe from same venv if present
    kaggle_exe = Path(sys.executable).with_name("kaggle.exe")
    if kaggle_exe.exists():
        tried.append(str(kaggle_exe))
        try:
            subprocess.check_call([str(kaggle_exe), *base_args])
            success = True
        except subprocess.CalledProcessError:
            success = False

    # 2) Use plain 'kaggle' on PATH
    if not success:
        tried.append("kaggle")
        try:
            subprocess.check_call(["kaggle", *base_args])
            success = True
        except Exception:
            success = False

    # 3) Fallback: python -m kaggle
    if not success:
        tried.append(f"{sys.executable} -m kaggle")
        try:
            subprocess.check_call([sys.executable, "-m", "kaggle", *base_args])
            success = True
        except Exception:
            success = False

    if not success:
        zips = list(DATA_DIR.glob("*.zip"))
        if not zips:
            print("Failed to download via Kaggle CLI. Ensure Kaggle is installed in this environment and credentials are set.")
            print("Tried commands:")
            for t in tried:
                print(f"  - {t} {' '.join(base_args)}")
            raise subprocess.CalledProcessError(returncode=1, cmd="kaggle download")
    for z in DATA_DIR.glob("*.zip"):
        print(f"Extracting {z} ...")
        import zipfile
        with zipfile.ZipFile(z, "r") as zip_ref:
            zip_ref.extractall(DATA_DIR)
        z.unlink()
    if not RAW_FILE.exists():
        print(f"Expected file not found after download: {RAW_FILE}")
        sys.exit(1)
    print(f"Downloaded dataset to {RAW_FILE}")


def load_and_clean() -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(RAW_FILE)
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    for col in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    df = df[df["age"].between(0, 120)]
    y = df["stroke"].astype(int)
    X = df.drop(columns=["stroke"])
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = ["age", "avg_glucose_level", "bmi"]
    binary_numeric = []
    for b in ["hypertension", "heart_disease"]:
        if b in X.columns and pd.api.types.is_numeric_dtype(X[b]):
            binary_numeric.append(b)
    categorical_features = [c for c in X.columns if c not in (set(numeric_features) | set(binary_numeric))]
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    binary_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))])
    categorical_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent")),
               ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    transformers = []
    if numeric_features:
        transformers.append(("num", numeric_transformer, [f for f in numeric_features if f in X.columns]))
    if binary_numeric:
        transformers.append(("bin", binary_transformer, [f for f in binary_numeric if f in X.columns]))
    if categorical_features:
        transformers.append(("cat", categorical_transformer, categorical_features))
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor


def make_models(class_weight="balanced"):
    XGBClassifier = _import_xgb()
    models = {
        "log_reg": LogisticRegression(max_iter=1000, class_weight=class_weight, solver="saga", n_jobs=-1),
        "rf": RandomForestClassifier(
            n_estimators=600, max_depth=None, min_samples_split=4, min_samples_leaf=2,
            class_weight=class_weight, n_jobs=-1, random_state=42
        ),
        "xgb": XGBClassifier(
            n_estimators=800, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            reg_lambda=1.0, reg_alpha=0.0,
            objective="binary:logistic", eval_metric="auc",
            n_jobs=-1, random_state=42, tree_method="hist",
        ),
    }
    return models


def fit_and_evaluate(X: pd.DataFrame, y: pd.Series, tune: bool = False, select_metric: str = "roc_auc", use_smote: bool = True, optimize_accuracy: bool = True):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    preprocessor = build_preprocessor(X_train)
    # Fit preprocessor to know output feature names (for constraints and neighbors)
    preprocessor.fit(X_train)
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    spw = max(1.0, neg / max(1, pos))
    models = make_models()
    try:
        if not use_smote:
            models["xgb"].set_params(scale_pos_weight=spw)
    except Exception:
        pass

    # Apply monotonic constraints to XGBoost so key risk factors are non-decreasing
    try:
        feature_names = list(preprocessor.get_feature_names_out())
        constraints = [0] * len(feature_names)
        def set_pos(prefix):
            for i, n in enumerate(feature_names):
                if n.startswith(prefix):
                    constraints[i] = 1
        # Positive monotonicity for these features
        set_pos("num__age")
        set_pos("num__avg_glucose_level")
        set_pos("num__bmi")
        set_pos("bin__hypertension")
        set_pos("bin__heart_disease")
        constraint_str = "(" + ",".join(str(c) for c in constraints) + ")"
        models["xgb"].set_params(monotone_constraints=constraint_str)
    except Exception:
        pass
    results = {}
    fitted = {}

    # Optional hyperparameter tuning via randomized search CV
    if tune:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        search_spaces = {
            "log_reg": {
                "model__C": np.logspace(-3, 2, 12),
                "model__penalty": ["l2"],
            },
            "rf": {
                "model__n_estimators": np.arange(300, 1201, 100),
                "model__max_depth": [None] + list(np.arange(3, 21)),
                "model__min_samples_split": np.arange(2, 11),
                "model__min_samples_leaf": np.arange(1, 6),
                "model__max_features": ["sqrt", "log2", None],
            },
            "xgb": {
                "model__n_estimators": np.arange(300, 1201, 100),
                "model__max_depth": np.arange(3, 9),
                "model__learning_rate": np.linspace(0.01, 0.2, 20),
                "model__subsample": np.linspace(0.7, 1.0, 7),
                "model__colsample_bytree": np.linspace(0.7, 1.0, 7),
                "model__reg_lambda": np.logspace(-2, 2, 10),
                "model__reg_alpha": np.logspace(-3, 1, 10),
            },
        }

    for name, est in models.items():
        steps = [("prep", preprocessor)]
        if use_smote:
            steps.append(("smote", SMOTE(random_state=42)))
        steps.append(("model", est))
        base_pipeline = ImbPipeline(steps=steps)
        clf = base_pipeline
        if tune:
            params = search_spaces[name]
            # Set scale_pos_weight again in tuner for xgb
            if name == "xgb":
                clf.set_params(model__scale_pos_weight=spw)
            tuner = RandomizedSearchCV(
                estimator=clf,
                param_distributions=params,
                n_iter=30,
                scoring="roc_auc",
                n_jobs=-1,
                cv=cv,
                random_state=42,
                verbose=1,
            )
            tuner.fit(X_train, y_train)
            clf = tuner.best_estimator_
            print(f"\n[{name}] best CV ROC AUC: {tuner.best_score_:.4f}")
        else:
            clf.fit(X_train, y_train)

        proba = clf.predict_proba(X_test)[:, 1]
        # Threshold optimization for accuracy if requested
        thresholds = np.linspace(0.05, 0.95, 19)
        y_true = y_test.values
        best_threshold = 0.5
        best_acc = -1.0
        if optimize_accuracy:
            for t in thresholds:
                preds_t = (proba >= t).astype(int)
                pos_rate = preds_t.mean()
                # Avoid degenerate thresholds that predict a single class
                if pos_rate < 0.02 or pos_rate > 0.98:
                    continue
                acc_t = (preds_t == y_true).mean()
                if acc_t > best_acc:
                    best_acc = acc_t
                    best_threshold = float(t)
        preds = (proba >= best_threshold).astype(int)
        auc = roc_auc_score(y_test, proba)
        acc = (preds == y_test.values).mean()
        results[name] = {"roc_auc": auc,
                         "accuracy": acc,
                         "best_threshold": float(best_threshold),
                         "report": classification_report(y_test, preds, digits=3, output_dict=False, zero_division=0)}
        fitted[name] = clf
        print(f"\n[{name}] ROC AUC: {auc:.4f} | Accuracy@t*: {acc:.4f} (t*={best_threshold:.2f})")
        print(results[name]["report"])

    # Selection metric
    metric_key = "accuracy" if optimize_accuracy else select_metric
    best_name = max(results.keys(), key=lambda k: results[k][metric_key])
    best = fitted[best_name]
    print(f"\nBest model: {best_name} ({metric_key}={results[best_name][metric_key]:.4f})")
    dump(best.named_steps["prep"], PREPROCESSOR_PATH)
    dump(best.named_steps["model"], MODEL_PATH)
    # Save best threshold for app defaults
    with open(THRESHOLD_PATH, "w", encoding="utf-8") as f:
        f.write(str(results[best_name]["best_threshold"]))
    transformer = best.named_steps["prep"]
    X_train_tx = transformer.transform(X_train)
    nn_scaler = StandardScaler(with_mean=True, with_std=True)
    X_train_tx_scaled = nn_scaler.fit_transform(X_train_tx)
    nn = NearestNeighbors(n_neighbors=5, metric="euclidean")
    nn.fit(X_train_tx_scaled)
    dump({"nn": nn, "scaler": nn_scaler}, NEIGHBORS_PATH)
    frame = X_train.copy()
    frame["stroke"] = y_train.values
    frame.to_csv(FEATURE_FRAME_PATH, index=False)
    print(f"\nArtifacts saved to: {ARTIFACTS_DIR.resolve()}")
    print(f"- Preprocessor: {PREPROCESSOR_PATH.name}")
    print(f"- Model: {MODEL_PATH.name}")
    print(f"- Neighbors index: {NEIGHBORS_PATH.name}")
    print(f"- Training feature frame: {FEATURE_FRAME_PATH.name}")


def load_artifacts():
    pre = load(PREPROCESSOR_PATH)
    model = load(MODEL_PATH)
    nn_pack = load(NEIGHBORS_PATH)
    frame = pd.read_csv(FEATURE_FRAME_PATH)
    return pre, model, nn_pack, frame


def prompt_user_inputs(schema_cols: List[str]) -> pd.DataFrame:
    print("\nEnter patient information (press Enter to accept defaults shown in [brackets]):")

    def ask(prompt_text, cast=str, default=None, allowed=None):
        while True:
            raw = input(f"- {prompt_text} [{default}]: ").strip()
            if raw == "" and default is not None:
                raw = str(default)
            try:
                val = cast(raw) if cast is not None else raw
            except Exception:
                print("  Invalid value, try again.")
                continue
            if allowed and val not in allowed:
                print(f"  Must be one of: {allowed}")
                continue
            return val

    fields = {}
    gender = ask("gender (Male/Female/Other)", str, "Female", {"Male", "Female", "Other"})
    ever_married = ask("ever_married (Yes/No)", str, "Yes", {"Yes", "No"})
    work_type = ask("work_type (Private/Self-employed/Govt_job/children/Never_worked)", str, "Private",
                    {"Private", "Self-employed", "Govt_job", "children", "Never_worked"})
    residence = ask("Residence_type (Urban/Rural)", str, "Urban", {"Urban", "Rural"})
    smoking = ask("smoking_status (never smoked/formerly smoked/smokes/Unknown)", str, "never smoked",
                  {"never smoked", "formerly smoked", "smokes", "Unknown"})
    age = ask("age (years)", float, 55)
    avg_glucose = ask("avg_glucose_level (mg/dL)", float, 95)
    bmi = ask("bmi (kg/m^2)", float, 26)
    hypertension = ask("hypertension (0=no, 1=yes)", int, 0, {0, 1})
    heart_disease = ask("heart_disease (0=no, 1=yes)", int, 0, {0, 1})
    fields.update(
        dict(
            gender=gender,
            age=age,
            hypertension=hypertension,
            heart_disease=heart_disease,
            ever_married=ever_married,
            work_type=work_type,
            Residence_type=residence,
            avg_glucose_level=avg_glucose,
            bmi=bmi,
            smoking_status=smoking,
        )
    )
    df = pd.DataFrame([fields])
    for col in schema_cols:
        if col not in df.columns:
            df[col] = np.nan
    return df[schema_cols]


def predict_interactive():
    pre, model, nn_pack, frame = load_artifacts()
    training_cols = pre.feature_names_in_.tolist()
    sample = prompt_user_inputs(training_cols)
    X_tx_model = pre.transform(sample)
    proba = model.predict_proba(X_tx_model)[:, 1][0]
    # Use saved threshold if available
    threshold = 0.5
    if THRESHOLD_PATH.exists():
        try:
            threshold = float(Path(THRESHOLD_PATH).read_text().strip())
        except Exception:
            threshold = 0.5
    pred = int(proba >= threshold)
    nn = nn_pack["nn"]
    scaler = nn_pack["scaler"]
    X_tx = pre.transform(sample)
    X_tx_scaled = scaler.transform(X_tx)
    dists, idxs = nn.kneighbors(X_tx_scaled, return_distance=True)
    idxs = idxs[0]
    dists = dists[0]
    print("\n=== Prediction ===")
    print(f"Stroke probability: {proba:.4f}")
    print(f"Predicted class: {'Stroke' if pred == 1 else 'No Stroke'} (threshold={threshold:.2f})")
    print("\nMost similar cases in training data:")
    similar = frame.iloc[idxs].copy()
    similar["distance"] = np.round(dists, 3)
    cols = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi",
            "gender", "ever_married", "work_type", "Residence_type", "smoking_status", "stroke", "distance"]
    cols = [c for c in cols if c in similar.columns]
    print(similar[cols].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Heart Stroke Prediction (Kaggle + ML)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train", help="Download data, train models, and save the best.")
    p_train.add_argument("--tune", action="store_true", help="Run hyperparameter tuning with CV for all models.")
    p_train.add_argument("--no-smote", action="store_true", help="Disable SMOTE oversampling.")
    p_train.add_argument("--metric", default="roc_auc", choices=["roc_auc", "accuracy"], help="Metric to select the best model (default switches to accuracy if threshold optimization enabled).")
    sub.add_parser("predict", help="Load saved model and run an interactive prediction.")
    args = parser.parse_args()
    if args.cmd == "train":
        download_from_kaggle()
        X, y = load_and_clean()
        fit_and_evaluate(
            X,
            y,
            tune=getattr(args, "tune", False),
            select_metric=getattr(args, "metric", "roc_auc"),
            use_smote=not getattr(args, "no_smote", False),
            optimize_accuracy=True,
        )
    elif args.cmd == "predict":
        if not (PREPROCESSOR_PATH.exists() and MODEL_PATH.exists() and NEIGHBORS_PATH.exists() and FEATURE_FRAME_PATH.exists()):
            print("Artifacts not found. Run `python C:/PROJECT/stroke_app.py train` first.")
            sys.exit(1)
        predict_interactive()


if __name__ == "__main__":
    main()


