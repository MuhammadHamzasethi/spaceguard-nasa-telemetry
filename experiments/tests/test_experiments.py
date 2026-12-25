"""Quick checks on made-up data. They need no NASA files:  pytest experiments"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import CHANNELS, Channel, load_partition, make_windows
from metrics import flag_everything_f1, score
from model import WindowBatches, balanced_class_weight, build_model


def channel(name, start, length, anomaly=()):
    labels = np.zeros(length, dtype=np.int8)
    labels[list(anomaly)] = 1
    return Channel(name, np.arange(start, start + length, dtype=float)[:, None], labels)


def window(rows, end, length):
    return rows[end - length + 1:end + 1, 0].tolist()


def test_a_window_ends_at_its_own_step_and_never_looks_ahead():
    rows, ends, _ = make_windows([channel("A", 0, 10)], length=4)
    assert window(rows, ends[-1], 4) == [6, 7, 8, 9]
    assert window(rows, ends[4], 4) == [2, 3, 4, 5]


def test_the_start_of_a_channel_repeats_its_first_row():
    rows, ends, _ = make_windows([channel("A", 5, 10)], length=4)
    assert window(rows, ends[0], 4) == [5, 5, 5, 6]


def test_a_window_never_mixes_two_channels():
    rows, ends, y = make_windows([channel("A", 0, 10), channel("B", 100, 10, anomaly=[1])], length=4)
    first_of_b = 9  # channel A gives 9 windows, because step 0 is dropped
    assert window(rows, ends[first_of_b], 4) == [100, 100, 100, 101]
    assert y[first_of_b] == 1 and y.sum() == 1


def test_train_and_validation_share_no_channel():
    for parts in CHANNELS.values():
        assert not set(parts["Train"]) & set(parts["Validation"])


def test_the_holdout_channels_stay_closed():
    with pytest.raises(ValueError, match="Holdout"):
        load_partition("unused", "unused", "SMAP", "Holdout")


def test_scores_match_a_case_worked_out_by_hand():
    result = score(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.7, 0.1]))
    assert (result["tp"], result["fn"], result["fp"], result["tn"]) == (1, 1, 1, 1)
    assert result["f1"] == result["precision"] == result["recall"] == 0.5
    assert flag_everything_f1(np.array([1, 0, 0, 0])) == pytest.approx(0.4)


def test_both_classes_weigh_the_same_in_total():
    y = np.array([1] * 10 + [0] * 90)
    weight = balanced_class_weight(y)
    assert weight[1] * 10 == pytest.approx(weight[0] * 90)


@pytest.mark.parametrize("relative", [False, True])
def test_the_network_gives_one_probability_for_each_window(relative):
    rows, ends, y = make_windows([channel("A", 0, 60, anomaly=[30])], length=50)
    model = build_model(50, 1, filters=4, dropout=0.3, learning_rate=1e-3, relative=relative)
    probability = model.predict(WindowBatches(rows, ends, y, 50), verbose=0)
    assert probability.shape == (59, 1)
    assert ((probability >= 0) & (probability <= 1)).all()


def test_the_relative_network_ignores_the_level_of_a_signal():
    model = build_model(50, 1, filters=4, dropout=0.3, learning_rate=1e-3, relative=True)
    signal = np.random.default_rng(0).normal(size=(1, 50, 1)).astype("float32")
    np.testing.assert_allclose(model.predict(signal, verbose=0), model.predict(signal + 5, verbose=0), atol=1e-4)
