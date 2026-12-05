"""Prediction, validation and explanation logic for the fraud monitoring app.

This module has no Streamlit dependency so it can be unit-tested and reused.
Everything about the model's inputs is *discovered* from the saved pipeline
rather than hard-coded.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "fraud_detection_pipeline.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.json"

# Searched in order. The first existing file becomes the monitoring dataset.
DATASET_CANDIDATES = [
    BASE_DIR / "data" / "AIML Dataset.csv",
    BASE_DIR / "AIML Dataset.csv",
    # BASE_DIR / "data" / "transactions.csv",
    BASE_DIR / "data" / "sample_transactions.csv",
    BASE_DIR / "sample_transactions.csv",
]

LABEL_COLUMN = "isFraud"  # ground-truth column in the training dataset (optional in uploads)
PRED_COLUMNS = ("predicted_class", "fraud_probability", "risk_category")
RISK_LEVELS = ("Low", "Medium", "High")

# Human-friendly labels. Only used for display; unknown columns fall back to their raw name.
FEATURE_LABELS = {
    "type": "Transaction type",
    "amount": "Amount",
    "oldbalanceOrg": "Sender balance (before)",
    "newbalanceOrig": "Sender balance (after)",
    "oldbalanceDest": "Receiver balance (before)",
    "newbalanceDest": "Receiver balance (after)",
}


class ModelError(RuntimeError):
    """Raised when the saved pipeline cannot be loaded or is not usable."""


# --------------------------------------------------------------------------- #
# Model loading and schema discovery
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelSchema:
    """Input schema of the pipeline, discovered from the fitted ColumnTransformer."""

    numeric: tuple[str, ...]
    categorical: dict[str, tuple[str, ...]]  # column -> categories seen during training
    order: tuple[str, ...]  # column order the pipeline was fitted with

    @property
    def features(self) -> tuple[str, ...]:
        return self.order


@dataclass
class LoadedModel:
    pipeline: object
    schema: ModelSchema
    positive_index: int
    classes: list
    classifier_name: str
    sha256: str
    sklearn_version: str
    load_warnings: list[str] = field(default_factory=list)


def _unwrap(transformer):
    """Return the last estimator of a (possibly nested) sub-pipeline."""
    steps = getattr(transformer, "steps", None)
    return steps[-1][1] if steps else transformer


def discover_schema(pipe) -> ModelSchema:
    pre = pipe[:-1] if len(pipe.steps) > 1 else None
    ct = None
    if pre is not None:
        for _, step in pipe.steps[:-1]:
            if hasattr(step, "transformers_"):
                ct = step
                break
    if ct is None:
        raise ModelError("Expected a Pipeline whose preprocessing step is a fitted ColumnTransformer.")

    numeric: list[str] = []
    categorical: dict[str, tuple[str, ...]] = {}
    for name, trans, cols in ct.transformers_:
        if name == "remainder" or isinstance(trans, str):  # 'drop' / 'passthrough'
            continue
        cols = [cols] if isinstance(cols, str) else list(cols)
        if not all(isinstance(c, str) for c in cols):
            raise ModelError("The pipeline was fitted on positional columns; named DataFrame columns are required.")
        est = _unwrap(trans)
        if hasattr(est, "categories_"):
            for c, cats in zip(cols, est.categories_):
                categorical[c] = tuple(str(v) for v in cats)
        else:
            numeric.extend(cols)

    fitted_order = getattr(pipe, "feature_names_in_", None)
    used = set(numeric) | set(categorical)
    if fitted_order is not None:
        order = tuple(c for c in fitted_order if c in used)
    else:
        order = tuple(numeric) + tuple(categorical)
    return ModelSchema(tuple(numeric), categorical, order)


def load_model(path: Path = MODEL_PATH) -> LoadedModel:
    """Load the saved pipeline. Only load pickle files you created yourself."""
    path = Path(path)
    if not path.is_file():
        raise ModelError(f"Model file not found: {path.name}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            pipe = joblib.load(path)
        except Exception as exc:  # noqa: BLE001 - surface any unpickling problem clearly
            raise ModelError(f"Could not load {path.name}: {exc}") from exc
    notes = [str(w.message) for w in caught if "version" in str(w.message).lower()]

    if not hasattr(pipe, "steps") or not hasattr(pipe, "predict_proba"):
        raise ModelError("The saved object must be an sklearn Pipeline that supports predict_proba().")
    classes = list(getattr(pipe, "classes_", []))
    if len(classes) != 2 or 1 not in [int(c) for c in classes]:
        raise ModelError(f"Expected a binary classifier with a positive class 1; found classes {classes}.")
    positive_index = [int(c) for c in classes].index(1)

    import sklearn

    return LoadedModel(
        pipeline=pipe,
        schema=discover_schema(pipe),
        positive_index=positive_index,
        classes=classes,
        classifier_name=type(pipe.steps[-1][1]).__name__,
        sha256=sha,
        sklearn_version=sklearn.__version__,
        load_warnings=notes,
    )


# --------------------------------------------------------------------------- #
# Risk classification
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Thresholds:
    """Configurable cut-offs applied to the model's fraud score.

    ``high`` is also the decision threshold: score >= high -> predicted fraud.
    ``medium`` marks the lower edge of the review band.
    """

    medium: float = 0.25
    high: float = 0.50

    def __post_init__(self):
        if not 0 < self.medium < self.high <= 1:
            raise ValueError("Thresholds must satisfy 0 < medium < high <= 1.")


def risk_category(prob: np.ndarray | pd.Series, th: Thresholds) -> np.ndarray:
    p = np.asarray(prob, dtype=float)
    return np.select([p >= th.high, p >= th.medium], ["High", "Medium"], default="Low")


def apply_thresholds(frame: pd.DataFrame, th: Thresholds) -> pd.DataFrame:
    """(Re)derive class and risk category from stored probabilities."""
    out = frame.copy()
    p = out["fraud_probability"].astype(float)
    out["predicted_class"] = (p >= th.high).astype(int)
    out["risk_category"] = risk_category(p, th)
    return out


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@dataclass
class ValidationResult:
    valid: pd.DataFrame  # original columns, numeric features cast to float
    rejected: pd.DataFrame  # original columns + source_row + rejection_reason
    missing_columns: list[str]
    duplicate_mask: pd.Series  # aligned with ``valid``
    total_rows: int

    @property
    def ok(self) -> bool:
        return not self.missing_columns


def _add_reason(reasons: pd.Series, mask: pd.Series, msg: str) -> None:
    if mask.any():
        cur = reasons.loc[mask]
        reasons.loc[mask] = np.where(cur == "", msg, cur + "; " + msg)


def validate_transactions(df: pd.DataFrame, schema: ModelSchema, row_offset: int = 2) -> ValidationResult:
    """Validate a raw frame against the pipeline schema without dropping rows silently.

    ``row_offset`` converts a 0-based position into the row number in the source file
    (2 for an uploaded CSV, because row 1 is the header).
    """
    missing = [c for c in schema.features if c not in df.columns]
    if missing:
        empty = df.iloc[0:0]
        return ValidationResult(empty, empty, missing, pd.Series(dtype=bool), len(df))

    work = df.reset_index(drop=True).copy()
    reasons = pd.Series("", index=work.index, dtype=object)

    numeric_clean = {}
    for col in schema.numeric:
        raw = work[col]
        num = pd.to_numeric(raw, errors="coerce")
        blank = raw.isna() | (raw.astype(str).str.strip() == "")
        _add_reason(reasons, blank, f"{col}: missing value")
        _add_reason(reasons, ~blank & num.isna(), f"{col}: not a number")
        finite_bad = num.notna() & ~np.isfinite(num.astype(float))
        _add_reason(reasons, finite_bad, f"{col}: not finite")
        _add_reason(reasons, num.notna() & ~finite_bad & (num < 0), f"{col}: negative value")
        numeric_clean[col] = num.astype(float)

    for col, allowed in schema.categorical.items():
        raw = work[col]
        blank = raw.isna() | (raw.astype(str).str.strip() == "")
        _add_reason(reasons, blank, f"{col}: missing value")
        unknown = ~blank & ~raw.astype(str).isin(allowed)
        _add_reason(reasons, unknown, f"{col}: unsupported value (allowed: {', '.join(allowed)})")

    bad = reasons != ""
    valid = work.loc[~bad].copy()
    for col, vals in numeric_clean.items():
        valid[col] = vals.loc[valid.index]
    valid.insert(0, "source_row", valid.index + row_offset)
    dup = valid.duplicated(subset=list(schema.features), keep="first")
    valid = valid.reset_index(drop=True)
    dup = dup.reset_index(drop=True)

    rejected = work.loc[bad].copy()
    rejected.insert(0, "source_row", rejected.index + row_offset)
    rejected["rejection_reason"] = reasons.loc[bad]
    return ValidationResult(valid, rejected.reset_index(drop=True), [], dup, len(work))


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def predict_proba(model: LoadedModel, frame: pd.DataFrame, chunk_size: int = 10_000) -> np.ndarray:
    """Vectorised fraud score for the positive class, processed in bounded chunks."""
    X = frame[list(model.schema.features)]
    parts = [
        model.pipeline.predict_proba(X.iloc[i : i + chunk_size])[:, model.positive_index]
        for i in range(0, len(X), chunk_size)
    ]
    return np.concatenate(parts) if parts else np.array([], dtype=float)


def append_predictions(model: LoadedModel, frame: pd.DataFrame, th: Thresholds) -> pd.DataFrame:
    """Return ``frame`` with predicted_class, fraud_probability, risk_category appended."""
    out = frame.copy()
    clash = [c for c in PRED_COLUMNS if c in out.columns]
    if clash:  # never overwrite user data
        out = out.rename(columns={c: f"{c}_input" for c in clash})
    out["fraud_probability"] = predict_proba(model, out)
    out = apply_thresholds(out, th)
    return out[[c for c in out.columns if c not in PRED_COLUMNS] + list(PRED_COLUMNS)]


def extract_labels(df: pd.DataFrame) -> pd.Series | None:
    """Ground-truth labels (0/1) if the frame has a usable ``isFraud`` column."""
    if LABEL_COLUMN not in df.columns:
        return None
    y = pd.to_numeric(df[LABEL_COLUMN], errors="coerce")
    if y.isna().any() or not set(y.unique()) <= {0.0, 1.0}:
        return None
    return y.astype(int)


# --------------------------------------------------------------------------- #
# Explanations (exact for linear models)
# --------------------------------------------------------------------------- #
def _readable_feature(name: str, schema: ModelSchema) -> str:
    base = name.split("__", 1)[-1]
    for col in schema.categorical:
        if base.startswith(col + "_"):
            return f"{FEATURE_LABELS.get(col, col)} = {base[len(col) + 1:]}"
    return FEATURE_LABELS.get(base, base)


def supports_linear_explanations(model: LoadedModel) -> bool:
    return hasattr(model.pipeline.steps[-1][1], "coef_")


def _linear_parts(model: LoadedModel):
    clf = model.pipeline.steps[-1][1]
    sign = 1.0 if model.positive_index == 1 else -1.0
    coef = sign * np.asarray(clf.coef_, dtype=float).ravel()
    intercept = sign * float(np.ravel(clf.intercept_)[0])
    return coef, intercept


# def global_coefficients(model: LoadedModel) -> pd.DataFrame | None:
#     """Coefficients on the transformed (standardised / one-hot) scale."""
#     if not supports_linear_explanations(model):
#         return None
#     pre = model.pipeline[:-1]
#     names = [_readable_feature(n, model.schema) for n in pre.get_feature_names_out()]
#     coef, _ = _linear_parts(model)
#     df = pd.DataFrame({"feature": names, "coefficient": coef})
#     df["abs_coefficient"] = df["coefficient"].abs()
#     return df.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


# def explain_transaction(model: LoadedModel, row: pd.DataFrame) -> tuple[pd.DataFrame, float] | None:
#     """Per-feature contribution to the log-odds: coefficient x transformed value.

#     Returns (table, intercept). intercept + sum(contribution) equals the model's
#     log-odds for the transaction. Returns None for non-linear classifiers.
#     """
#     if not supports_linear_explanations(model):
#         return None
#     pre = model.pipeline[:-1]
#     Xt = pre.transform(row[list(model.schema.features)].iloc[[0]])
#     Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
#     coef, intercept = _linear_parts(model)
#     names = [_readable_feature(n, model.schema) for n in pre.get_feature_names_out()]
#     out = pd.DataFrame({"feature": names, "transformed_value": Xt[0], "coefficient": coef, "contribution": Xt[0] * coef})
#     out = out.reindex(out["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)
#     return out, intercept

def _get_shap_values(model: LoadedModel, frame: pd.DataFrame):
    import shap

    pre = model.pipeline[:-1]
    clf = model.pipeline.steps[-1][1]

    X = pre.transform(frame[list(model.schema.features)])
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)

    explainer = shap.TreeExplainer(clf)
    values = explainer.shap_values(X)

    if isinstance(values, list):
        values = values[model.positive_index]
    elif values.ndim == 3:
        values = values[:, :, model.positive_index]

    base = explainer.expected_value
    if isinstance(base, (list, np.ndarray)):
        base = np.asarray(base).flatten()[model.positive_index]

    names = [_readable_feature(n, model.schema)
             for n in pre.get_feature_names_out()]

    return np.asarray(values), float(base), names


def global_coefficients(model: LoadedModel, frame: pd.DataFrame) -> pd.DataFrame | None:
    if frame.empty:
        return None

    values, _, names = _get_shap_values(model, frame.head(200))

    df = pd.DataFrame({
        "feature": names,
        "importance": np.abs(values).mean(axis=0)
    })

    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def explain_transaction(model: LoadedModel, row: pd.DataFrame):
    values, base, names = _get_shap_values(model, row.iloc[[0]])

    table = pd.DataFrame({
        "feature": names,
        "contribution": values[0]
    })

    table = table.reindex(
        table["contribution"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)

    return table, base
# --------------------------------------------------------------------------- #
# Data sources
# --------------------------------------------------------------------------- #
def find_dataset() -> Path | None:
    return next((p for p in DATASET_CANDIDATES if p.is_file()), None)


def count_csv_rows(path: Path, block: int = 1 << 24) -> int:
    """Count data rows by scanning bytes, without parsing the whole file."""
    n, last = 0, b"\n"
    with open(path, "rb") as fh:
        while chunk := fh.read(block):
            n += chunk.count(b"\n")
            last = chunk[-1:]
    if last != b"\n":
        n += 1
    return max(n - 1, 0)  # minus header


def read_csv_page(path: Path, offset: int, size: int) -> pd.DataFrame:
    """Read ``size`` rows starting at data-row ``offset`` (0-based) without loading the file."""
    skip = range(1, offset + 1) if offset else None
    return pd.read_csv(path, skiprows=skip, nrows=size)


def make_demo_transactions(schema: ModelSchema, n: int = 20, seed: int = 7) -> pd.DataFrame:
    """SYNTHETIC demonstration rows in the model's schema. Not real transactions, no labels."""
    rng = np.random.default_rng(seed)
    types_all = list(schema.categorical.get("type", ("PAYMENT",)))
    rows = []
    for i in range(n):
        t = types_all[i % len(types_all)]
        amount = float(np.round(rng.lognormal(9.5, 1.4), 2))
        old = float(np.round(amount * rng.uniform(1.0, 6.0), 2))
        new = max(old - amount, 0.0)
        if i % 5 == 4:  # a few "balance fully drained" scenarios
            old, new = amount, 0.0
        dest_old = float(np.round(rng.choice([0.0, rng.lognormal(10, 1.5)]), 2))
        dest_new = dest_old + amount if t in ("TRANSFER", "CASH_OUT") and i % 3 else dest_old
        rows.append({"type": t, "amount": amount, "oldbalanceOrg": old, "newbalanceOrig": float(np.round(new, 2)),
                     "oldbalanceDest": dest_old, "newbalanceDest": float(np.round(dest_new, 2))})
    df = pd.DataFrame(rows)
    # Keep only columns the model knows, in model order.
    df = df[[c for c in schema.features if c in df.columns]]
    for c in schema.features:
        if c not in df.columns:
            df[c] = 0.0
    return df[list(schema.features)]


# --------------------------------------------------------------------------- #
# Evaluation artefacts
# --------------------------------------------------------------------------- #
# Values printed by the notebook (cells 56-57): LogisticRegression, 30% stratified
# hold-out, default 0.5 decision threshold. Used only if model_metrics.json is absent.
NOTEBOOK_RESULTS = {
    "source": "Notebook output (cells 56-57)",
    "deployed_model": "Logistic Regression",
    "models": {
        "Logistic Regression": {"confusion_matrix": [[822653, 46270], [18, 752]], "deployed": True}
    },
}


def metrics_from_confusion(cm: Iterable[Iterable[int]]) -> dict[str, float]:
    (tn, fp), (fn, tp) = [[float(v) for v in r] for r in cm]
    total = tn + fp + fn + tp
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "accuracy": (tp + tn) / total,
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "mcc": (tp * tn - fp * fn) / denom if denom else float("nan"),
    }


def load_evaluation() -> dict:
    """Prefer model_metrics.json (exported from the notebook); else the notebook's printed results."""
    if METRICS_PATH.is_file():
        try:
            data = json.loads(METRICS_PATH.read_text())
            data["source"] = "model_metrics.json (exported from the notebook)"
            return data
        except (json.JSONDecodeError, OSError):
            pass
    return NOTEBOOK_RESULTS