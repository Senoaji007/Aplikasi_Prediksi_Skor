"""
models.py
=========
Eksperimen pelatihan & evaluasi model :
  - Model utama   : XGBoost (klasifikasi hasil H/D/A + regresi skor)
  - Benchmark     : Random Forest
  - Baseline      : Logistic Regression (klasifikasi)
  - Pembagian data: time-based split (kronologis) untuk mencegah
    kebocoran data dari masa depan ke masa lalu.
  - Interpretabilitas: SHAP (SHapley Additive exPlanations).
"""

from __future__ import annotations

import hashlib
import os

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder

from features import FEATURE_COLUMNS

RANDOM_STATE = 42
MODEL_CACHE_PATH = os.path.join(os.path.dirname(__file__), ".cache_model_artifacts.joblib")


def _classification_metrics(y_true, y_pred) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def _dataset_fingerprint(feature_df: pd.DataFrame, test_frac: float) -> str:
    """
    Sidik jari ringan dari data fitur & konfigurasi pelatihan, dipakai untuk
    memvalidasi cache model di disk -- kalau datanya persis sama dengan
    training terakhir, model tidak perlu dilatih ulang dari nol.
    """
    key_parts = [
        hashlib.sha256(pd.util.hash_pandas_object(feature_df, index=False).values.tobytes()).hexdigest(),
        xgb.__version__, "elo-v1",
        str(len(feature_df)),
        str(feature_df["Date"].max()) if "Date" in feature_df.columns and len(feature_df) else "",
        str(test_frac),
        ",".join(FEATURE_COLUMNS),
    ]
    return hashlib.md5("|".join(key_parts).encode()).hexdigest()


def _load_model_cache(fingerprint: str) -> dict | None:
    if not os.path.exists(MODEL_CACHE_PATH):
        return None
    try:
        cached = joblib.load(MODEL_CACHE_PATH)
        if cached.get("fingerprint") != fingerprint:
            return None
        artifacts = cached["artifacts"]
        # Explainer SHAP dibangun ulang (cepat) alih-alih di-pickle, untuk
        # menghindari ketidakcocokan versi shap antar proses/deploy.
        artifacts["explainer"] = shap.TreeExplainer(artifacts["xgb_clf"])
        return artifacts
    except Exception:
        return None


def _save_model_cache(fingerprint: str, artifacts: dict) -> None:
    try:
        to_save = {k: v for k, v in artifacts.items() if k != "explainer"}
        joblib.dump({"fingerprint": fingerprint, "artifacts": to_save}, MODEL_CACHE_PATH)
    except Exception:
        pass  # Cache disk bersifat opsional; kegagalan menulis tidak fatal


from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from scipy.stats import poisson


def _choose_weight(model, x, y):
    """Tune draw decision on the final fifth of training only. A,D,H order."""
    cut = int(len(x) * .8)
    med = x.iloc[:cut].median().fillna(0)
    fit = clone(model).fit(x.iloc[:cut].fillna(med), y[:cut])
    prob = fit.predict_proba(x.iloc[cut:].fillna(med))

    def objective(weight):
        pred = (prob * [1, weight, 1]).argmax(axis=1)
        return accuracy_score(y[cut:], pred) + f1_score(y[cut:], pred, average="macro")

    return max([1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.6], key=objective)


def _score(home, away, outcome):
    """Most likely independent Poisson score conditional on the decision."""
    goals = np.arange(int(max(home, away)) + 3)
    joint = np.outer(poisson.pmf(goals, home), poisson.pmf(goals, away))
    diff = goals[:, None] - goals
    joint[np.sign(diff) != outcome - 1] = -1
    return tuple(map(int, np.unravel_index(joint.argmax(), joint.shape)))


@st.cache_resource(show_spinner=False)
def train_and_evaluate(feature_df, test_frac=.15):
    df = feature_df.dropna(subset=["FTHG", "FTAG", "FTR"]).sort_values("Date").reset_index(drop=True)
    key = _dataset_fingerprint(df, test_frac)
    cached = _load_model_cache(key)
    if cached is not None:
        return cached
    n = int(len(df) * (1 - test_frac))
    encoder = LabelEncoder().fit(["A", "D", "H"])
    y = encoder.transform(df.FTR)
    if not 0 < n < len(df) or len(set(y[:int(.8*n)])) != 3:
        raise ValueError("Data latih harus memuat A, D, H serta menyisakan data uji.")
    x = df[FEATURE_COLUMNS].astype(float)
    train = x.iloc[:n]
    med = train.median().fillna(0)
    tr, te = train.fillna(med), x.iloc[n:].fillna(med)
    params = dict(n_estimators=105, max_depth=2, learning_rate=.045, min_child_weight=12,
                  reg_lambda=6, subsample=.85, colsample_bytree=.8, random_state=42, n_jobs=2)
    rf = dict(n_estimators=300, max_depth=8, min_samples_leaf=15, random_state=42, n_jobs=2)
    main = xgb.XGBClassifier(**params)
    models = {"XGBoost": main, "Random Forest": RandomForestClassifier(**rf),
              "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=.04))}
    weights, metrics, decisions = {}, {}, {}
    for name, model in models.items():
        weights[name] = _choose_weight(model, train, y[:n])
        prob = model.fit(tr, y[:n]).predict_proba(te)
        decisions[name] = (prob * [1, weights[name], 1]).argmax(axis=1)
        metrics[name] = _classification_metrics(y[n:], decisions[name])

    targets = df[["FTHG", "FTAG"]].to_numpy()
    scores = {}
    goal_model = xgb.XGBRegressor(objective="count:poisson", **params)
    for name, reg in [("XGBoost", goal_model), ("Random Forest", RandomForestRegressor(**rf))]:
        pred = np.column_stack([clone(reg).fit(tr, col).predict(te) for col in targets[:n].T])
        exact = [_score(h, a, c) for (h, a), c in zip(pred, decisions[name])]
        scores[name] = {"RMSE": np.sqrt(mean_squared_error(targets[n:], pred)),
                        "MAE": mean_absolute_error(targets[n:], pred),
                        "Skor tepat": np.mean(np.all(exact == targets[n:], axis=1))}

    # Freeze holdout metrics before fitting production models on all completed matches.
    med = x.median().fillna(0)
    full = x.fillna(med)
    main.fit(full, y)
    home, away = [clone(goal_model).fit(full, col) for col in targets.T]
    artifacts = dict(xgb_clf=main, xgb_home=home, xgb_away=away, medians=med,
                     metrics=metrics, score_metrics=scores, weights=weights,
                     label_encoder=encoder, explainer=shap.TreeExplainer(main),
                     n_train=n, n_test=len(te))
    _save_model_cache(key, artifacts)
    return artifacts


def predict_match(artifacts, snapshot):
    x = pd.DataFrame([snapshot])[FEATURE_COLUMNS].fillna(artifacts["medians"])
    prob = artifacts["xgb_clf"].predict_proba(x)[0]
    idx = int(np.argmax(prob * [1, artifacts["weights"]["XGBoost"], 1]))
    home, away = [float(artifacts[k].predict(x)[0]) for k in ("xgb_home", "xgb_away")]
    return dict(predicted_score=_score(home, away, idx), decision="ADH"[idx],
                win_probability=dict(zip("ADH", prob)),
                shap_values=_extract_shap_for_class(artifacts["explainer"], x, idx),
                feature_row=x.iloc[0])


def _extract_shap_for_class(explainer, x: pd.DataFrame, class_idx: int) -> pd.Series:
    """Mengekstrak nilai SHAP untuk satu kelas, menangani beberapa versi API shap."""
    raw = explainer.shap_values(x)
    if isinstance(raw, list):
        sv = np.array(raw[class_idx])[0]
    else:
        arr = np.array(raw)
        if arr.ndim == 3:  # (n_samples, n_features, n_classes)
            sv = arr[0, :, class_idx]
        else:
            sv = arr[0]
    return pd.Series(sv, index=x.columns)

