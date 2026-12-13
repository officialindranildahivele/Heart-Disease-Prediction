import pytest

from training_utils import select_threshold


def test_select_threshold_uses_validation_labels():
    threshold, accuracy = select_threshold(
        [0, 0, 1, 1],
        [0.1, 0.4, 0.6, 0.9],
    )

    assert threshold == 0.41
    assert accuracy == 1.0


def test_select_threshold_keeps_first_threshold_on_tie():
    threshold, accuracy = select_threshold(
        [0, 1],
        [0.2, 0.8],
        thresholds=[0.4, 0.6],
    )

    assert threshold == 0.4
    assert accuracy == 1.0


@pytest.mark.parametrize(
    ("labels", "probabilities", "thresholds", "message"),
    [
        ([], [], None, "must not be empty"),
        ([0], [], None, "same length"),
        ([2], [0.5], None, "binary"),
        ([0], [1.5], None, "probabilities"),
        ([0], [0.5], [], "thresholds must not be empty"),
    ],
)
def test_select_threshold_rejects_invalid_inputs(
    labels, probabilities, thresholds, message
):
    with pytest.raises(ValueError, match=message):
        select_threshold(labels, probabilities, thresholds)
