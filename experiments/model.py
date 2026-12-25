"""A small 1D convolutional network in TensorFlow (Keras).

It sees the last `window` time steps and gives the probability that the newest one is anomalous. The
Decision Tree only sees the last 10 steps; a longer window is the "longer memory" the README asks for.
"""

import math

import numpy as np
import tensorflow as tf


class WindowBatches(tf.keras.utils.PyDataset):
    """Builds the windows of one batch at a time, so they never all have to fit in memory."""

    def __init__(self, rows, ends, y, window, batch_size=512, shuffle=False, class_weight=None, seed=0):
        super().__init__()
        self.rows, self.ends, self.y = rows, ends, y
        self.steps = np.arange(-window + 1, 1)
        self.batch_size, self.shuffle, self.class_weight = batch_size, shuffle, class_weight
        self.random = np.random.default_rng(seed)
        self.order = np.arange(len(ends))
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.ends) / self.batch_size)

    def __getitem__(self, index):
        picked = self.order[index * self.batch_size:(index + 1) * self.batch_size]
        x = self.rows[self.ends[picked][:, None] + self.steps]
        y = self.y[picked].astype(np.float32)
        if self.class_weight is None:
            return x, y
        return x, y, np.where(y == 1, self.class_weight[1], self.class_weight[0]).astype(np.float32)

    def on_epoch_end(self):
        if self.shuffle:
            self.random.shuffle(self.order)


def balanced_class_weight(y):
    """Anomalies are rare, so each one counts for more. Same formula as scikit-learn's "balanced"."""
    anomalous = int(y.sum())
    return {0: len(y) / (2 * (len(y) - anomalous)), 1: len(y) / (2 * anomalous)}


def build_model(window, features, filters, dropout, learning_rate, relative):
    """With `relative`, every window is rescaled by its own average and spread.

    The network then sees how a signal moves compared with its recent past, not its absolute level,
    which is different for every channel and says little about a new one.
    """
    rescale = [tf.keras.layers.LayerNormalization(axis=1, center=False, scale=False)] if relative else []
    model = tf.keras.Sequential([
        tf.keras.Input((window, features)),
        *rescale,
        tf.keras.layers.Conv1D(filters, 5, strides=2, activation="relu"),
        tf.keras.layers.Conv1D(filters, 5, strides=2, activation="relu"),
        tf.keras.layers.GlobalMaxPooling1D(),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate), loss="binary_crossentropy")
    return model


def fit(channels, settings, seed, make_windows, callbacks=()):
    """Trains one network on these channels."""
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    rows, ends, y = make_windows(channels, settings["window"], settings["train_stride"])
    batches = WindowBatches(rows, ends, y, settings["window"], shuffle=True,
                            class_weight=balanced_class_weight(y), seed=seed)
    model = build_model(settings["window"], rows.shape[1], settings["filters"], settings["dropout"],
                        settings["learning_rate"], settings["relative"])
    model.fit(batches, epochs=settings["epochs"], verbose=0, callbacks=list(callbacks))
    return model


def predict(model, channels, window, make_windows, stride=1):
    """Returns (labels, probabilities) for every time step of these channels."""
    rows, ends, y = make_windows(channels, window, stride)
    probability = model.predict(WindowBatches(rows, ends, y, window, batch_size=4096), verbose=0)
    return y, probability[:, 0]
