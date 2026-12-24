import math
import numpy as np
import torch
from torch.utils.data import Dataset

# ----------------------------
# Helpers for synthetic signals
# ----------------------------


def make_sine_sequence(T, rng,
                       A_range=(0.5, 1.5),
                       f_range=(0.01, 0.08),   # cycles per step
                       phase_range=(0.0, 2*math.pi),
                       offset_range=(-0.2, 0.2),
                       noise_sigma_range=(0.01, 0.05)):
    """
    Returns x: (T,) float32
    """
    A = rng.uniform(*A_range)
    f = rng.uniform(*f_range)
    phi = rng.uniform(*phase_range)
    b = rng.uniform(*offset_range)
    sigma = rng.uniform(*noise_sigma_range)

    t = np.arange(T, dtype=np.float32)
    x = A * np.sin((2 * math.pi * f * t) + phi) + b
    x = x + rng.normal(0.0, sigma, size=T).astype(np.float32)
    return x.astype(np.float32)


def inject_anomalies(x, rng, *,
                     spike_prob=0.7,
                     level_shift_prob=0.5,
                     noise_burst_prob=0.5,
                     dropout_prob=0.3,
                     freq_change_prob=0.3):
    """
    x: (T,) numpy float32
    Returns:
      x_corrupt: (T,) numpy float32
      labels: (T,) numpy int64 (1 where anomaly injected)
    """
    T = x.shape[0]
    y = x.copy()        # the corrupted version

    # labels will record where SOME anomaly occurred
    labels = np.zeros(T, dtype=np.int64)

    def mark(lo, hi):       # excludes `hi`
        labels[lo:hi] = 1

    # 1) spikes: 1-3 random spikes
    if rng.random() < spike_prob:
        n = rng.integers(1, 4)
        for _ in range(n):
            t0 = rng.integers(0, T)
            mag = rng.uniform(2.0, 4.0) * (1 if rng.random() < 0.5 else -1)
            y[t0] += mag
            labels[t0] = 1

    # 2) level shift (step) for a segment
    if rng.random() < level_shift_prob:
        lo = rng.integers(0, T - 20)
        hi = rng.integers(lo + 10, min(T, lo + 80))
        shift = rng.uniform(0.5, 1.5) * (1 if rng.random() < 0.5 else -1)
        y[lo:hi] += shift
        mark(lo, hi)

    # 3) noise burst (variance jump)
    if rng.random() < noise_burst_prob:
        lo = rng.integers(0, T - 20)
        hi = rng.integers(lo + 10, min(T, lo + 80))
        sigma_burst = rng.uniform(0.2, 0.6)
        y[lo:hi] += rng.normal(0.0, sigma_burst, size=(hi - lo)).astype(np.float32)
        mark(lo, hi)

    # 4) dropout / flatline
    if rng.random() < dropout_prob:
        lo = rng.integers(0, T - 20)
        hi = rng.integers(lo + 10, min(T, lo + 80))
        y[lo:hi] = y[lo]  # flatline
        mark(lo, hi)

    # 5) frequency change in second half (subtle anomaly)
    if rng.random() < freq_change_prob:
        split = rng.integers(T//3, 2*T//3)
        # rebuild tail with different freq but same amplitude-ish
        tail_len = T - split
        # estimate amplitude roughly from data
        A_est = max(0.5, float(np.std(x)) * 2.0)
        f2 = rng.uniform(0.09, 0.16)
        phi2 = rng.uniform(0.0, 2*math.pi)
        t = np.arange(tail_len, dtype=np.float32)
        y[split:] = A_est * np.sin(2 * math.pi * f2 * t + phi2) + float(np.mean(x))
        mark(split, T)

    return y.astype(np.float32), labels


# ----------------------------
# Dataset
# ----------------------------


class SineDataset(Dataset):
    """
    Produce dataset that can be loaded into a DataLoader

    mode="train" or "val": normal-only sequences
    mode="test": returns (x_anom, x_clean, labels)
    """
    def __init__(self, n_sequences, T, seed=42, mode='train'):
        self.n = n_sequences
        self.mode = mode        # `train`, `val`, and `test`
        self.rng = np.random.default_rng(seed)

        self.clean_sequences = [make_sine_sequence(T, self.rng) for _ in range(n_sequences)]

        # if `test`: corrupt the sequences, and record the locations
        if mode == 'test':
            self.anomalous_sequences = []
            self.labels_for_sequences = []
            for x in self.clean_sequences:
                y, labels = inject_anomalies(x, self.rng)
                self.anomalous_sequences.append(y)
                self.labels_for_sequences.append(labels)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        x_clean = self.clean_sequences[idx]

        # if `train` or `val`, return x_clean
        if self.mode in ('train', 'val'):
            # return (T, 1)
            return torch.from_numpy(x_clean).unsqueeze(-1)  # float32

        # otherwise in `test`; return x_corrupted, x_clean, labels
        else:
            x_anom = self.anomalous_sequences[idx]
            labels = self.labels_for_sequences[idx]
            return (
                torch.from_numpy(x_anom).unsqueeze(-1),     # (T,1)
                torch.from_numpy(x_clean).unsqueeze(-1),    # (T,1)
                torch.from_numpy(labels)                    # (T,)
            )
