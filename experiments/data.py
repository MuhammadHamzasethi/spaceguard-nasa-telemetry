"""Loads the NASA telemetry exactly as cell 54A of the notebook does: same labels, same channel split.

Holdout channels are left out on purpose. The notebook scored them once and promised that no model
would be changed after that, so load_partition() refuses to open them.
"""

import ast
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = {
    "SMAP": {
        "Train": [
            "A-1", "A-2", "A-3", "A-6", "A-7", "A-8", "A-9", "B-1", "D-1", "D-11", "D-5",
            "D-6", "D-7", "D-8", "D-9", "E-13", "E-3", "E-5", "E-7", "F-2", "F-3", "G-1",
            "G-2", "G-6", "P-1", "P-3", "P-4", "P-7", "R-1", "S-1", "T-1", "T-2",
        ],
        "Validation": ["A-5", "D-12", "D-2", "E-1", "E-12", "E-2", "E-9", "F-1", "G-4", "P-2", "T-3"],
    },
    "MSL": {
        "Train": [
            "D-14", "D-15", "F-5", "F-7", "M-1", "M-2", "M-3", "M-6", "M-7", "P-10", "P-11",
            "P-14", "P-15", "T-13", "T-5", "T-9",
        ],
        "Validation": ["F-8", "M-4", "T-12", "T-4", "T-8"],
    },
}

# Rows, normal samples and anomalous samples printed by the notebook. A different number means different data.
EXPECTED = {
    ("SMAP", "Train"): (256725, 223427, 33298),
    ("SMAP", "Validation"): (88061, 76620, 11441),
    ("MSL", "Train"): (48964, 43761, 5203),
    ("MSL", "Validation"): (10686, 9606, 1080),
}


@dataclass
class Channel:
    """One telemetry channel. `signal` has one row for each time step."""

    name: str
    signal: np.ndarray
    labels: np.ndarray


def read_label_map(label_file):
    """Channel name -> list of (start, end) anomalies. Both ends are included."""
    table = pd.read_csv(label_file)
    label_map = {}
    for row in table.itertuples():
        label_map.setdefault(row.chan_id, []).extend(ast.literal_eval(row.anomaly_sequences))
    return label_map


def open_source(path):
    """Returns a function that reads one channel, from Kaggle's archive.zip or from an unzipped folder."""
    path = Path(path)
    if path.is_dir():
        files = {f.stem: f for f in path.rglob("*.npy") if f.parent.name == "test"}
        return lambda name: np.load(files[name], allow_pickle=False)

    archive = zipfile.ZipFile(path)
    members = {}
    for member in archive.namelist():
        parts = member.split("/")
        if member.endswith(".npy") and len(parts) >= 2 and parts[-2] == "test":
            members.setdefault(parts[-1][:-4], member)
    return lambda name: np.load(io.BytesIO(archive.read(members[name])), allow_pickle=False)


def load_partition(source, label_file, spacecraft, partition, check=True):
    """Loads the Train or Validation channels of one spacecraft."""
    if partition not in ("Train", "Validation"):
        raise ValueError("Only Train and Validation may be used here. The Holdout channels stay closed.")

    read_channel = open_source(source)
    label_map = read_label_map(label_file)
    channels = []
    for name in CHANNELS[spacecraft][partition]:
        signal = read_channel(name)
        labels = np.zeros(len(signal), dtype=np.int8)
        for start, end in label_map[name]:
            labels[start:end + 1] = 1
        channels.append(Channel(name, signal, labels))

    if check:
        # The notebook drops the first row of every channel, so it is not counted here either.
        y = np.concatenate([c.labels[1:] for c in channels])
        found = (len(y), int((y == 0).sum()), int((y == 1).sum()))
        if found != EXPECTED[(spacecraft, partition)]:
            raise ValueError(f"{spacecraft} {partition}: {found}, but the notebook had {EXPECTED[(spacecraft, partition)]}")
    return channels


def causal_features(signal):
    """The notebook's features for the Decision Tree: the signal plus 11 values about the recent past."""
    signal = np.asarray(signal, dtype=np.float64)
    telemetry = pd.Series(signal[:, 0])
    difference = telemetry.diff()
    columns = [signal, telemetry.shift(1), difference, difference.abs()]
    for window in (5, 10):
        rolling = telemetry.rolling(window, min_periods=1)
        columns += [rolling.mean(), rolling.std(ddof=0), rolling.min(), rolling.max()]
    return np.column_stack(columns)[1:]


def make_windows(channels, length, stride=1):
    """Cuts each channel into windows of `length` steps. A window's label is the label of its last step.

    A window never looks ahead and never crosses into another channel. At the start of a channel, where
    there is not enough past yet, the first row is repeated.

    Returns (rows, ends, y). `rows` holds all channels one after the other, `ends` says where each window
    stops, and window i is rows[ends[i] - length + 1 : ends[i] + 1]. Keeping positions instead of
    copies saves several gigabytes of memory.
    """
    rows, ends, labels, offset = [], [], [], 0
    for channel in channels:
        padding = np.repeat(channel.signal[:1], length - 1, axis=0)
        rows.append(np.concatenate([padding, channel.signal]))
        steps = np.arange(1, len(channel.signal), stride)  # step 0 is dropped, as in the notebook
        ends.append(offset + length - 1 + steps)
        labels.append(channel.labels[steps])
        offset += len(padding) + len(channel.signal)
    return np.concatenate(rows).astype(np.float32), np.concatenate(ends), np.concatenate(labels)
