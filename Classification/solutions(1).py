from __future__ import annotations
import numpy as np
from inputs import *
from support import safeguarded_newton_update

def confusion_matrix(y_true, y_pred, classes) -> np.ndarray:
    """Rows = actual class, columns = predicted class, in `classes` order."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.asarray(classes)

    n_classes = len(classes)
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for i, actual in enumerate(classes):
        for j, predicted in enumerate(classes):
            matrix[i, j] = np.sum((y_true == actual) & (y_pred == predicted))
    return matrix


# ---------------------------------------------------------------- Task 2
def _safe_divide(numerator, denominator) -> float:
    """Return numerator / denominator, or 0.0 when the denominator is 0."""
    return float(numerator / denominator) if denominator else 0.0


def binary_metrics(y_true, y_pred) -> dict[str, float]:
    """Accuracy, precision, recall and F1 with label 1 as the positive class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, np.array([0, 1])).ravel()

    return {
        "accuracy": float((tp + tn) / len(y_true)),
        "precision": _safe_divide(tp, tp + fp),
        "recall": _safe_divide(tp, tp + fn),
        "f1": _safe_divide(2 * tp, 2 * tp + fp + fn),
    }


# ---------------------------------------------------------------- Task 3
def standardize_train_apply(X_train, X_other) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit mean/scale on training rows only and apply them to both matrices."""
    X_train = np.asarray(X_train, dtype=float)
    X_other = np.asarray(X_other, dtype=float)

    mean = X_train.mean(axis=0)
    scale = X_train.std(axis=0)            # population std (ddof=0)
    scale = np.where(scale == 0, 1.0, scale)  # constant feature -> scale 1

    X_train_std = (X_train - mean) / scale
    X_other_std = (X_other - mean) / scale
    return X_train_std, X_other_std, mean, scale


# ---------------------------------------------------------------- Task 4
def knn_posterior(x, X_train, y_train, K, classes) -> np.ndarray:
    """Fraction of the K nearest training rows that belong to each class."""
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)

    distances = np.linalg.norm(X_train - np.asarray(x, dtype=float), axis=1)
    # Stable sort: equal distances keep the lower training-row index first.
    nearest = np.argsort(distances, kind="stable")[:K]
    neighbour_labels = y_train[nearest]

    return np.array([np.mean(neighbour_labels == c) for c in classes], dtype=float)


# ---------------------------------------------------------------- Task 5
def bayes_and_one_nn_error(p) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise Bayes error min(p, 1-p) and asymptotic 1-NN error 2p(1-p)."""
    p = np.asarray(p, dtype=float)
    bayes_error = np.minimum(p, 1 - p)
    one_nn_error = 2 * p * (1 - p)
    return bayes_error, one_nn_error


# ---------------------------------------------------------------- Task 6
def gaussian_log_likelihood(x, mean, var) -> float:
    """Sum of independent per-feature Gaussian log densities."""
    x = np.asarray(x, dtype=float)
    mean = np.asarray(mean, dtype=float)
    var = np.maximum(np.asarray(var, dtype=float), VARIANCE_FLOOR)

    log_density = -0.5 * np.log(2 * np.pi * var) - 0.5 * (x - mean) ** 2 / var
    return float(np.sum(log_density))


# ---------------------------------------------------------------- Task 7
def gaussian_nb_parameters(X, y) -> dict[str, np.ndarray]:
    """Empirical priors plus per-class feature means and floored variances."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    classes = np.unique(y)

    prior = np.array([np.mean(y == c) for c in classes])
    mean = np.array([X[y == c].mean(axis=0) for c in classes])
    var = np.array([X[y == c].var(axis=0) for c in classes])  # ddof=0
    var = np.maximum(var, VARIANCE_FLOOR)

    return {"classes": classes, "prior": prior, "mean": mean, "var": var}


# ---------------------------------------------------------------- Task 8
def bernoulli_nb_parameters(X, y, alpha=1.0) -> dict[str, np.ndarray]:
    """Unsmoothed priors and Laplace-smoothed P(feature = 1 | class)."""
    X = np.asarray(X)
    y = np.asarray(y)
    classes = np.unique(y)

    prior = np.array([np.mean(y == c) for c in classes])
    prob = np.array([
        (X[y == c].sum(axis=0) + alpha) / (np.sum(y == c) + 2 * alpha)
        for c in classes
    ])

    return {"classes": classes, "prior": prior, "prob": prob}


# ---------------------------------------------------------------- Task 9
def stable_sigmoid(z) -> np.ndarray:
    """Sigmoid that never evaluates exp of a large positive number."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0

    # z >= 0:  1 / (1 + e^{-z})   (e^{-z} <= 1)
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    # z <  0:  e^{z} / (1 + e^{z}) (e^{z} < 1)
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


# ---------------------------------------------------------------- Task 10
def binary_cross_entropy(y, p) -> float:
    """Mean binary cross-entropy with probabilities clipped to [1e-12, 1-1e-12]."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), PROB_CLIP, 1 - PROB_CLIP)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ---------------------------------------------------------------- Task 11 (optional)
def logistic_gradient(X, y, w, l2=0.0) -> np.ndarray:
    """Gradient of mean cross-entropy + (l2/2)·||w[1:]||²; intercept unpenalised."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)

    p = stable_sigmoid(X @ w)
    penalised_w = w.copy()
    penalised_w[0] = 0.0  # D = diag(0, 1, ..., 1)

    return X.T @ (p - y) / len(y) + l2 * penalised_w


# ---------------------------------------------------------------- Task 12 (optional)
def logistic_hessian(X, w, l2=0.0) -> np.ndarray:
    """H = Xᵀ diag(p(1-p)) X / N + l2·D, built without an N×N matrix."""
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)

    p = stable_sigmoid(X @ w)
    weights = p * (1 - p)

    D = np.eye(X.shape[1])
    D[0, 0] = 0.0
    # (X.T * weights) scales column n of X.T by weights[n]  ==  X.T @ diag(weights)
    return (X.T * weights) @ X / len(X) + l2 * D


# ---------------------------------------------------------------- Task 13
def softmax_loss_probabilities(X, W, t) -> tuple[float, np.ndarray]:
    """Mean multiclass cross-entropy (via log-sum-exp) and softmax probabilities."""
    X = np.asarray(X, dtype=float)
    W = np.asarray(W, dtype=float)
    t = np.asarray(t)

    scores = X @ W
    shifted = scores - scores.max(axis=1, keepdims=True)  # row-wise stabilisation
    exp_scores = np.exp(shifted)
    row_sums = exp_scores.sum(axis=1)

    # loss_n = log Σ_k exp(s_nk) - s_n,t_n   (the shift cancels)
    target_scores = shifted[np.arange(len(t)), t]
    mean_loss = np.mean(np.log(row_sums) - target_scores)

    probabilities = exp_scores / row_sums[:, None]
    return float(mean_loss), probabilities


# ---------------------------------------------------------------- Task 14
def svm_primal_objective(X, y_pm1, w, b, C) -> tuple[float, float]:
    """Summed hinge loss and the soft-margin objective ||w||²/2 + C·Σ hinge."""
    X = np.asarray(X, dtype=float)
    y_pm1 = np.asarray(y_pm1, dtype=float)
    w = np.asarray(w, dtype=float)

    margins = y_pm1 * (X @ w + b)
    hinge_sum = float(np.sum(np.maximum(0.0, 1.0 - margins)))
    objective = 0.5 * float(w @ w) + C * hinge_sum
    return hinge_sum, float(objective)


# ---------------------------------------------------------------- Task 15
def rbf_kernel(X, Z, gamma) -> np.ndarray:
    """K[i, j] = exp(-gamma · ||X[i] - Z[j]||²)."""
    X = np.asarray(X, dtype=float)
    Z = np.asarray(Z, dtype=float)

    # ||x - z||² = ||x||² + ||z||² - 2 x·z, computed for all pairs at once.
    sq_dist = (
        np.sum(X * X, axis=1)[:, None]
        + np.sum(Z * Z, axis=1)[None, :]
        - 2 * X @ Z.T
    )
    sq_dist = np.maximum(sq_dist, 0.0)  # remove tiny negative round-off
    return np.exp(-gamma * sq_dist)


# ---------------------------------------------------------------- Task 16
def node_impurities(class_counts) -> tuple[float, float]:
    """(Gini, base-2 entropy) of a node given its class counts."""
    counts = np.asarray(class_counts, dtype=float)
    total = counts.sum()
    if total == 0:
        return 0.0, 0.0

    p = counts[counts > 0] / total  # dropping zeros implements 0·log 0 = 0
    gini = 1.0 - np.sum(p ** 2)
    entropy = -np.sum(p * np.log2(p))
    return float(gini), float(entropy)


# ---------------------------------------------------------------- Task 17
def _gini_of_labels(labels, classes) -> float:
    counts = np.array([np.sum(labels == c) for c in classes])
    return node_impurities(counts)[0]


def best_gini_split(X, y) -> tuple[int | None, float | None, float]:
    """Best single split `x_j <= threshold` by Gini gain (first one wins ties)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n = len(y)
    classes = np.unique(y)

    no_split = (None, None, 0.0)
    parent_gini = _gini_of_labels(y, classes)
    if parent_gini == 0:
        return no_split  # pure node

    best = no_split
    best_gain = 0.0
    for feature in range(X.shape[1]):
        values = np.unique(X[:, feature])  # sorted distinct values
        # Midpoints between consecutive distinct values -> both children non-empty.
        for low, high in zip(values[:-1], values[1:]):
            threshold = float(low + (high - low) / 2)
            goes_left = X[:, feature] <= threshold
            n_left = goes_left.sum()
            n_right = n - n_left

            child_gini = (
                n_left * _gini_of_labels(y[goes_left], classes)
                + n_right * _gini_of_labels(y[~goes_left], classes)
            ) / n
            gain = parent_gini - child_gini

            # Must beat the current best by more than the tolerance.
            if gain > best_gain + GAIN_TOL:
                best_gain = float(gain)
                best = (feature, threshold, best_gain)
    return best


# ---------------------------------------------------------------- Task 18
def bootstrap_oob(n_samples, seed=42) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap indices (with replacement) and sorted out-of-bag indices."""
    rng = np.random.default_rng(seed)
    bootstrap = rng.integers(0, n_samples, n_samples)
    oob = np.setdiff1d(np.arange(n_samples), bootstrap)  # sorted, may be empty
    return bootstrap, oob


# ---------------------------------------------------------------- Task 19
def majority_vote(predictions, classes) -> np.ndarray:
    """Majority label per query column; ties go to the smallest class label."""
    predictions = np.asarray(predictions)
    classes = np.sort(np.asarray(classes))  # sorted so argmax tie -> smallest label

    # vote_counts[k, m] = number of models predicting classes[k] for query m
    vote_counts = np.array([(predictions == c).sum(axis=0) for c in classes])
    return classes[np.argmax(vote_counts, axis=0)]


# ---------------------------------------------------------------- Task 20
def select_f1_threshold(y_validation, p_validation, thresholds) -> tuple[float, np.ndarray]:
    """F1 for each threshold (predict 1 when p >= t); return the first best."""
    y_validation = np.asarray(y_validation)
    p_validation = np.asarray(p_validation, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)

    f1_scores = np.array([
        binary_metrics(y_validation, (p_validation >= t).astype(int))["f1"]
        for t in thresholds
    ])
    best_threshold = float(thresholds[np.argmax(f1_scores)])  # argmax -> first tie
    return best_threshold, f1_scores


# ============================================================================
# Part II: Complete classifiers
# ============================================================================

# ---------------------------------------------------------------- Task 21
def knn_model_selection(X_train, y_train, X_validation, y_validation, k_values) -> tuple[int, np.ndarray]:
    """Validation accuracy for each K; return the first K with the best accuracy."""
    y_train = np.asarray(y_train)
    y_validation = np.asarray(y_validation)
    classes = np.unique(y_train)

    accuracies = []
    for K in k_values:
        posteriors = np.array([
            knn_posterior(x, X_train, y_train, int(K), classes) for x in X_validation
        ])
        # argmax picks the first (smallest) class on ties; map index -> label.
        predictions = classes[posteriors.argmax(axis=1)]
        accuracies.append(float(np.mean(predictions == y_validation)))

    accuracies = np.array(accuracies)
    best_k = int(k_values[np.argmax(accuracies)])
    return best_k, accuracies


# ---------------------------------------------------------------- Task 22
def _gaussian_log_scores(X_train, y_train, X_query):
    params = gaussian_nb_parameters(X_train, y_train)
    log_prior = np.log(params["prior"])
    scores = np.array([
        [
            log_prior[k] + gaussian_log_likelihood(x, params["mean"][k], params["var"][k])
            for k in range(len(params["classes"]))
        ]
        for x in X_query
    ])
    return scores, params["classes"]


def _bernoulli_log_scores(X_train, y_train, X_query, alpha):
    params = bernoulli_nb_parameters(X_train, y_train, alpha)
    prob = np.clip(params["prob"], PROB_CLIP, 1 - PROB_CLIP)
    X_query = np.asarray(X_query, dtype=float)

    # Present features contribute log p, absent features contribute log(1 - p).
    scores = (
        X_query @ np.log(prob).T
        + (1 - X_query) @ np.log(1 - prob).T
        + np.log(params["prior"])
    )
    return scores, params["classes"]


def naive_bayes_predict(X_train, y_train, X_query, kind="gaussian", alpha=1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian or Bernoulli NB: (predicted labels, posteriors, classes)."""
    if kind == "gaussian":
        log_scores, classes = _gaussian_log_scores(X_train, y_train, X_query)
    else:
        log_scores, classes = _bernoulli_log_scores(X_train, y_train, X_query, alpha)

    # Normalise in log space: subtract the row max before exponentiating.
    shifted = np.exp(log_scores - log_scores.max(axis=1, keepdims=True))
    posteriors = shifted / shifted.sum(axis=1, keepdims=True)

    predictions = classes[log_scores.argmax(axis=1)]  # smallest label wins ties
    return predictions, posteriors, classes


# ---------------------------------------------------------------- Task 23
def logistic_gradient_descent(X, y, learning_rate=0.1, max_steps=500, tol=1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Unregularised batch gradient descent on mean binary cross-entropy."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)

    def mean_loss(weights):
        z = X @ weights
        return float(np.mean(np.logaddexp(0, z) - y * z))  # log(1 + e^z) - y z

    w = np.zeros(X.shape[1], dtype=float)
    loss_history = [mean_loss(w)]

    for _ in range(max_steps):
        p = stable_sigmoid(X @ w)
        gradient = X.T @ (p - y) / n
        if np.linalg.norm(gradient) <= tol:
            break  # converged: stop before updating
        w = w - learning_rate * gradient
        loss_history.append(mean_loss(w))

    return w, np.asarray(loss_history)


# ---------------------------------------------------------------- Task 23 optional extension
def logistic_newton(X, y, l2=0.1, max_steps=50, tol=1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Optional: regularised Newton / IRLS using Tasks 11–12 and the safeguard."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    def objective(weights):
        z = X @ weights
        return float(np.mean(np.logaddexp(0, z) - y * z) + 0.5 * l2 * np.sum(weights[1:] ** 2))

    w = np.zeros(X.shape[1])
    history = [objective(w)]

    for _ in range(max_steps):
        gradient = logistic_gradient(X, y, w, l2)
        if np.linalg.norm(gradient) <= tol:
            break
        # With l2 > 0 and both labels present, H is positive definite.
        H = logistic_hessian(X, w, l2)
        newton_step = np.linalg.solve(H, gradient)
        w = safeguarded_newton_update(X, y, w, newton_step, l2)
        history.append(objective(w))

    return w, np.array(history)


# ---------------------------------------------------------------- Task 24
def decision_tree_train_predict(X_train, y_train, X_query, max_depth=4, min_samples_split=2) -> tuple[dict[str, object], np.ndarray]:
    """Greedy Gini tree as nested dicts, plus predictions for X_query."""
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    X_query = np.asarray(X_query, dtype=float)

    def grow(X, y, depth):
        labels, counts = np.unique(y, return_counts=True)
        node = {"prediction": int(labels[np.argmax(counts)])}  # smallest-label ties

        is_leaf = (
            depth >= max_depth
            or len(y) < min_samples_split
            or len(labels) == 1
        )
        if is_leaf:
            return node

        feature, threshold, _gain = best_gini_split(X, y)
        if feature is None:
            return node  # no positive-gain split

        goes_left = X[:, feature] <= threshold
        node["feature"] = int(feature)
        node["threshold"] = float(threshold)
        node["left"] = grow(X[goes_left], y[goes_left], depth + 1)
        node["right"] = grow(X[~goes_left], y[~goes_left], depth + 1)
        return node

    def predict_one(x, node):
        while "feature" in node:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["prediction"]

    tree = grow(X_train, y_train, depth=0)
    predictions = np.array([predict_one(x, tree) for x in X_query], dtype=int)
    return tree, predictions


# ---------------------------------------------------------------- Task 25
def forest_oob(X, y, X_query, n_estimators=30, max_depth=None, max_features=None, seed=42) -> dict[str, object]:
    """Bagged sklearn trees with hand-written bootstrap, voting and OOB scoring."""
    from sklearn.tree import DecisionTreeClassifier  # allowed for Task 25 only

    X = np.asarray(X)
    y = np.asarray(y)
    n_rows, n_features = X.shape
    classes = np.unique(y)

    if max_features is None:
        max_features = max(1, int(np.sqrt(n_features)))

    master_rng = np.random.default_rng(seed)
    query_predictions = []                                   # one row per tree
    oob_votes = np.zeros((n_rows, len(classes)), dtype=int)  # [row, class]

    for _ in range(n_estimators):
        # Order matters: bootstrap seed first, then tree seed.
        bootstrap_seed = int(master_rng.integers(0, 2**31 - 1))
        tree_seed = int(master_rng.integers(0, 2**31 - 1))

        bootstrap, oob = bootstrap_oob(n_rows, bootstrap_seed)
        tree = DecisionTreeClassifier(
            max_depth=max_depth,
            max_features=max_features,
            random_state=tree_seed,
        ).fit(X[bootstrap], y[bootstrap])

        query_predictions.append(tree.predict(X_query))

        if len(oob) > 0:  # skip empty OOB prediction calls
            oob_pred = tree.predict(X[oob])
            for k, c in enumerate(classes):
                oob_votes[oob, k] += oob_pred == c  # oob indices are distinct

    # Every OOB tree casts exactly one vote, so the vote total = OOB tree count.
    oob_counts = oob_votes.sum(axis=1)
    covered = oob_counts > 0

    oob_predictions = np.full(n_rows, -1, dtype=int)
    oob_predictions[covered] = classes[oob_votes[covered].argmax(axis=1)]

    if covered.any():
        oob_accuracy = float(np.mean(oob_predictions[covered] == y[covered]))
    else:
        oob_accuracy = float("nan")

    return {
        "predictions": majority_vote(np.array(query_predictions), classes),
        "oob_predictions": oob_predictions,
        "oob_counts": oob_counts,
        "oob_accuracy": oob_accuracy,
        "oob_coverage": float(covered.mean()),
    }
