from math import isfinite


def select_threshold(y_true, probabilities, thresholds=None):
    labels = list(y_true)
    scores = [float(probability) for probability in probabilities]
    candidates = (
        [float(threshold) for threshold in thresholds]
        if thresholds is not None
        else [step / 100 for step in range(35, 66)]
    )

    if not labels:
        raise ValueError("y_true must not be empty")
    if len(labels) != len(scores):
        raise ValueError("y_true and probabilities must have the same length")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("y_true values must be binary")
    if any(not isfinite(score) or score < 0 or score > 1 for score in scores):
        raise ValueError("probabilities must be finite values between 0 and 1")
    if not candidates:
        raise ValueError("thresholds must not be empty")
    if any(
        not isfinite(threshold) or threshold < 0 or threshold > 1
        for threshold in candidates
    ):
        raise ValueError("thresholds must be finite values between 0 and 1")

    best_threshold = candidates[0]
    best_accuracy = -1.0

    for threshold in candidates:
        correct = sum(
            (score >= threshold) == bool(label)
            for label, score in zip(labels, scores)
        )
        accuracy = correct / len(labels)

        if accuracy > best_accuracy:
            best_threshold = threshold
            best_accuracy = accuracy

    return best_threshold, best_accuracy
