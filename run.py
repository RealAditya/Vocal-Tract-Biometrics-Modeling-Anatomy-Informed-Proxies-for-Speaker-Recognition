import os
import json
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from matplotlib import use as mpl_use
mpl_use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


SEED = 42
RNG = np.random.default_rng(SEED)
random.seed(SEED)


@dataclass
class VocalTractParams:
    subject_id: str
    vocal_tract_length_cm: float
    formant1_hz_mean: float
    formant2_hz_mean: float
    formant3_hz_mean: float
    nasal_coupling: float
    glottal_tilt: float
    lip_rounding: float


def sample_subject_params(num_subjects: int) -> List[VocalTractParams]:
    subjects: List[VocalTractParams] = []
    for s in range(num_subjects):
        subject_id = f"S{s:02d}"
        # Physiologically plausible but simplified priors (simulation only)
        vtl = RNG.normal(17.0, 1.2)  # vocal tract length in cm
        f1 = RNG.normal(500 - (vtl - 17) * 15, 30)
        f2 = RNG.normal(1500 - (vtl - 17) * 35, 50)
        f3 = RNG.normal(2500 - (vtl - 17) * 50, 70)
        nasal = np.clip(RNG.beta(2, 8), 0.0, 1.0)
        tilt = np.clip(RNG.normal(0.3, 0.08), 0.0, 1.0)
        lip = np.clip(RNG.normal(0.5, 0.12), 0.0, 1.0)
        subjects.append(
            VocalTractParams(
                subject_id=subject_id,
                vocal_tract_length_cm=float(vtl),
                formant1_hz_mean=float(f1),
                formant2_hz_mean=float(f2),
                formant3_hz_mean=float(f3),
                nasal_coupling=float(nasal),
                glottal_tilt=float(tilt),
                lip_rounding=float(lip),
            )
        )
    return subjects


def synthesize_observations(params: VocalTractParams, num_samples: int) -> np.ndarray:
    # Add per-sample noise to simulate session/channel variation
    f1 = RNG.normal(params.formant1_hz_mean, 25, size=num_samples)
    f2 = RNG.normal(params.formant2_hz_mean, 40, size=num_samples)
    f3 = RNG.normal(params.formant3_hz_mean, 60, size=num_samples)
    nasal = RNG.normal(params.nasal_coupling, 0.03, size=num_samples)
    tilt = RNG.normal(params.glottal_tilt, 0.03, size=num_samples)
    lip = RNG.normal(params.lip_rounding, 0.05, size=num_samples)
    vtl = RNG.normal(params.vocal_tract_length_cm, 0.2, size=num_samples)
    features = np.stack([f1, f2, f3, nasal, tilt, lip, vtl], axis=1)
    return features


def build_dataset(subjects: List[VocalTractParams], samples_per_subject: int) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    rows: List[Dict[str, float]] = []
    for idx, s in enumerate(subjects):
        Xs = synthesize_observations(s, samples_per_subject)
        X_list.append(Xs)
        y_list.append(np.full(samples_per_subject, idx))
        rows.append({
            "subject_id": s.subject_id,
            "vocal_tract_length_cm": s.vocal_tract_length_cm,
            "formant1_hz_mean": s.formant1_hz_mean,
            "formant2_hz_mean": s.formant2_hz_mean,
            "formant3_hz_mean": s.formant3_hz_mean,
            "nasal_coupling": s.nasal_coupling,
            "glottal_tilt": s.glottal_tilt,
            "lip_rounding": s.lip_rounding,
        })
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    overview = pd.DataFrame(rows)
    return X, y, overview


def train_classifier(X: np.ndarray, y: np.ndarray) -> Pipeline:
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=200, multi_class="ovr", random_state=SEED)),
    ])
    clf.fit(X, y)
    return clf


def make_verification_trials(clf: Pipeline, X_test: np.ndarray, y_test: np.ndarray, n_trials: int = 5) -> pd.DataFrame:
    # Create n_trials pair verification with cosine-like proxy via probabilities
    probs = clf.predict_proba(X_test)
    # Score: max class probability for claimed identity
    trials = []
    indices = RNG.choice(len(X_test), size=n_trials, replace=False)
    for i in indices:
        claimed = int(y_test[i])
        score = float(probs[i, claimed])
        label = 1  # genuine
        trials.append({"trial_id": len(trials), "claimed_id": claimed, "score": score, "label": label})
    # Add impostor by mismatching labels
    for i in indices:
        claimed = int((y_test[i] + 1) % (np.max(y_test) + 1))
        score = float(probs[i, claimed])
        label = 0  # impostor
        trials.append({"trial_id": len(trials), "claimed_id": claimed, "score": score, "label": label})
    df = pd.DataFrame(trials).head(n_trials)  # ensure exactly 5 rows as requested
    return df


def ensure_outputs_dir() -> str:
    out_dir = os.path.join(os.getcwd(), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def save_overview(overview: pd.DataFrame, out_dir: str) -> None:
    overview.to_csv(os.path.join(out_dir, "subjects_overview.csv"), index=False)


def save_confusion_matrix(clf: Pipeline, X_test: np.ndarray, y_test: np.ndarray, out_dir: str) -> None:
    y_pred = clf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm)
    fig, ax = plt.subplots(figsize=(4, 4))
    disp.plot(ax=ax, colorbar=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=180)
    plt.close(fig)


def save_roc(clf: Pipeline, X_test: np.ndarray, y_test: np.ndarray, out_dir: str) -> Tuple[np.ndarray, np.ndarray, float]:
    # One-vs-rest ROC using max prob as verification score
    probs = clf.predict_proba(X_test)
    scores = probs[np.arange(len(y_test)), y_test]
    labels = np.ones_like(scores)  # treat as genuine for ROC baseline; simulate impostors by shuffling
    impostor_scores = probs[np.arange(len(y_test)), RNG.integers(0, np.max(y_test) + 1, size=len(y_test))]
    all_scores = np.concatenate([scores, impostor_scores])
    all_labels = np.concatenate([np.ones_like(scores), np.zeros_like(impostor_scores)])
    fpr, tpr, _ = roc_curve(all_labels, all_scores)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray')
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("Verification ROC (Simulated)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_curve.png"), dpi=180)
    plt.close(fig)
    return fpr, tpr, roc_auc


def save_report(acc: float, roc_auc: float, out_dir: str) -> None:
    text = (
        "Vocal Tract Biometrics – Simulated Report\n"
        f"Identification accuracy: {acc:.3f}\n"
        f"Verification AUC: {roc_auc:.3f}\n"
        "Notes: No audio used; parameters synthesized from simple priors.\n"
        "Dataset reference: VCTK Corpus (link in README).\n"
    )
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(text)


def main() -> None:
    out_dir = ensure_outputs_dir()

    # 1) Simulate subjects and observations
    subjects = sample_subject_params(num_subjects=8)
    X, y, overview = build_dataset(subjects, samples_per_subject=50)

    # 2) Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.35, random_state=SEED, stratify=y)

    # 3) Train classifier
    clf = train_classifier(X_train, y_train)

    # 4) Evaluation artifacts
    y_pred = clf.predict(X_test)
    acc = float((y_pred == y_test).mean())
    save_overview(overview, out_dir)
    save_confusion_matrix(clf, X_test, y_test, out_dir)
    fpr, tpr, roc_auc = save_roc(clf, X_test, y_test, out_dir)

    # 5) 5 verification trials (exactly 5 rows)
    trials = make_verification_trials(clf, X_test, y_test, n_trials=5)
    trials.to_csv(os.path.join(out_dir, "verification_trials.csv"), index=False)

    # 6) Summary report
    save_report(acc, roc_auc, out_dir)

    print(json.dumps({
        "accuracy": acc,
        "roc_auc": roc_auc,
        "outputs": [
            os.path.join(out_dir, "subjects_overview.csv"),
            os.path.join(out_dir, "verification_trials.csv"),
            os.path.join(out_dir, "confusion_matrix.png"),
            os.path.join(out_dir, "roc_curve.png"),
            os.path.join(out_dir, "report.txt"),
        ],
    }, indent=2))


if __name__ == "__main__":
    main()


