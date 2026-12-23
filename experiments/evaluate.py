"""Repeated source-grouped cross-validation for cover/stego pairs."""
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _classifier(name):
    if name == "lda":
        return make_pipeline(StandardScaler(),
                             LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                  random_state=42, n_jobs=-1)


def swap_pairs(cover, stego, seed):
    """Negative control: swap cover and stego in a random half of the pairs."""
    swap = np.random.default_rng(seed).random(len(cover)) < 0.5
    return (np.where(swap[:, None], stego, cover),
            np.where(swap[:, None], cover, stego))


def evaluate(cover, stego, groups, classifier, repeats=5, folds=5, boot=1000):
    """AUC and P_E=(P_FA+P_MD)/2 at the default 0.5 threshold, out of fold.

    A pair and all tiles of one source image always share a fold.
    ci_low/ci_high: 95% bootstrap interval of the AUC over source images.
    """
    X = np.concatenate([cover, stego])
    y = np.repeat([0, 1], len(cover))
    g = np.concatenate([groups, groups])
    scores, aucs, errors = [], [], []
    for repeat in range(repeats):
        out = np.zeros(len(y))
        splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=repeat)
        for train, test in splitter.split(X, y, g):
            model = _classifier(classifier).fit(X[train], y[train])
            out[test] = model.predict_proba(X[test])[:, 1]
        scores.append(out)
        aucs.append(roc_auc_score(y, out))
        errors.append((np.mean(out[y == 0] >= 0.5) + np.mean(out[y == 1] < 0.5)) / 2)

    mean_score = np.mean(scores, axis=0)
    names = np.unique(g)
    members = [np.flatnonzero(g == name) for name in names]
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(boot):
        picked = np.concatenate([members[i] for i in rng.integers(0, len(names), len(names))])
        samples.append(roc_auc_score(y[picked], mean_score[picked]))
    return {"auc": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
            "p_e": float(np.mean(errors)), "p_e_std": float(np.std(errors)),
            "ci_low": float(np.percentile(samples, 2.5)),
            "ci_high": float(np.percentile(samples, 97.5))}
