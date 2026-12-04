"""
Preprocessing (the report's Dataset section): turn each recording's heart-rate
and movement export into labeled heart-rate windows.

Input: a folder of <recording>_hr.npz files written by our heart-rate pipeline
(SLEAP keypoints -> heart rate and swim-bladder movement). Each file holds
    frame_t                       capture time of every video frame (s)
    stationary                    True for frames where the fish is not moving
    rr_t, hr_bpm                  time (s) and value (beats/min) of each heartbeat
    grid_hr, grid_stationary      heart rate on a regular grid, and where the fish is still
    bout_onset_t, bout_offset_t   start and end of every movement bout (s)
    meta_json                     recording name and duration

For one window length T, every recording gives
    pre-bout windows    the T seconds ending at a bout onset          (label 1)
    post-bout windows   the T seconds starting where a bout ends      (label 2)
    baseline windows    still stretches at least 3 s from any bout    (label 0)
A window is kept only if the fish is still for all of it and the heart rate is
defined throughout (no missing beats).

Run on its own to print the report's dataset table:
    python preprocess.py hr_dataset
"""
import json
import sys
from pathlib import Path

import numpy as np

WINDOW_LENGTHS = [0.5, 0.75, 1.0, 1.5, 2.0]   # seconds
GRID_STEP = 0.1        # s between heart-rate samples in a window (L = T / 0.1)
BASELINE_GAP = 3.0     # s a baseline window must keep from any bout
BASELINE_STEP = 0.5    # s between candidate baseline windows (they overlap)
FRAME_GAP = 0.25       # s; a longer jump in frame times is a dropped-frame stall
STALL_GUARD = 1.0      # s; bouts starting this close to a stall are false


def heart_rate_on_grid(rr_t, hr_bpm, t, max_gap):
    """Linearly interpolate the beat-to-beat heart rate at times t. Times outside
    the beats, or farther than max_gap from the nearest beat, become NaN."""
    hr = np.interp(t, rr_t, hr_bpm)
    j = np.clip(np.searchsorted(rr_t, t), 1, len(rr_t) - 1)
    nearest = np.minimum(np.abs(t - rr_t[j - 1]), np.abs(t - rr_t[j]))
    hr[(t < rr_t[0]) | (t > rr_t[-1]) | (nearest > max_gap)] = np.nan
    return hr


def features(v):
    """The 8 summary features used by logistic regression and the MLP."""
    slope = np.polyfit(np.arange(len(v)), v, 1)[0]
    return np.array([v.mean(), v.std(), slope, v[0], v[-1], v[-1] - v[0],
                     v.min(), v.max()])


def recording_windows(path, T, rng):
    """All labeled windows of length T (s) in one recording.
    Returns (recording name, list of (z-scored heart-rate vector, label), number of bouts)."""
    z = np.load(path)
    meta = json.loads(str(z["meta_json"]))
    frame_t, still = z["frame_t"], z["stationary"]
    rr_t, hr_bpm = z["rr_t"], z["hr_bpm"]
    onsets, offsets = z["bout_onset_t"], z["bout_offset_t"]

    # Remove false bouts: across a dropped-frame stall the fish appears to jump.
    dt = np.diff(frame_t)
    stalls = frame_t[1:][dt > max(FRAME_GAP, 5 * np.median(dt[dt > 0]))]
    real = np.array([not np.any(np.abs(stalls - o) <= STALL_GUARD) for o in onsets],
                    dtype=bool)
    onsets, offsets = onsets[real], offsets[real]

    # z-score with this recording's own mean and spread of stationary heart rate,
    # so a model cannot recognize a fish by its resting rate.
    ref = z["grid_hr"][z["grid_stationary"]]
    ref = ref[np.isfinite(ref)]
    if ref.size < 8 or ref.std() < 1e-6:
        return meta["rec"], [], len(onsets)        # too little heart rate to use
    mu, sd = ref.mean(), ref.std()
    max_gap = 2.5 * np.median(np.diff(rr_t))       # no heart rate farther than this from a beat
    n = max(2, round(T / GRID_STEP))
    duration = meta["duration_s"]

    def window(t0):
        """z-scored heart rate on [t0, t0 + T], or None if unusable."""
        if t0 < 0 or t0 + T > duration + 1e-9:
            return None
        frames = (frame_t >= t0) & (frame_t < t0 + T)
        if not frames.any() or not still[frames].all():   # fish must be still
            return None
        v = heart_rate_on_grid(rr_t, hr_bpm, t0 + GRID_STEP * np.arange(n), max_gap)
        return None if np.isnan(v).any() else (v - mu) / sd

    pre = [(v, 1) for v in map(window, onsets - T) if v is not None]
    post = [(v, 2) for v in map(window, offsets) if v is not None]

    # Baseline: still windows every 0.5 s, at least 3 s from every bout ...
    near_bout = [(o - T - BASELINE_GAP, f + BASELINE_GAP) for o, f in zip(onsets, offsets)]
    base, t0 = [], 0.0
    while t0 + T <= duration + 1e-9:
        if not any(t0 < hi and t0 + T > lo for lo, hi in near_bout):
            v = window(t0)
            if v is not None:
                base.append((v, 0))
        t0 += BASELINE_STEP
    # ... capped so one mostly-still recording cannot dominate the class.
    cap = max(len(pre), len(post)) or 10           # 10 if the recording has no bout windows
    if len(base) > cap:
        base = [base[i] for i in sorted(rng.choice(len(base), size=cap, replace=False))]
    return meta["rec"], pre + post + base, len(onsets)


def build_dataset(folder, T, seed=0):
    """Windows of length T from every recording in `folder`, as a dict of arrays:
    X (n, L) heart rate, F (n, 8) features, y (n,) labels, rec (n,) recording names,
    plus the number of bouts in the recordings that contributed windows."""
    paths = sorted(Path(folder).glob("*_hr.npz"))
    if not paths:
        sys.exit(f"no *_hr.npz files in {folder}")
    rng = np.random.default_rng(seed)              # baseline subsampling
    X, y, rec, n_bouts = [], [], [], 0
    for path in paths:
        name, windows, bouts = recording_windows(path, T, rng)
        if windows:
            n_bouts += bouts
        for v, label in windows:
            X.append(v)
            y.append(label)
            rec.append(name)
    return dict(X=np.array(X, dtype=np.float32), F=np.array([features(v) for v in X]),
                y=np.array(y), rec=np.array(rec), n_bouts=n_bouts)


def test_recordings(recs, seed=0):
    """The held-out test recordings: the last 15% of a seeded shuffle of the
    recordings (a 70 / 15 / 15% train / validation / test split by recording)."""
    names = sorted(set(recs))
    np.random.default_rng(seed).shuffle(names)
    n_train_val = round(0.70 * len(names)) + round(0.15 * len(names))
    return set(names[n_train_val:])


def cv_folds(recs, k=5, seed=0):
    """Assign whole recordings to k cross-validation folds (seeded)."""
    names = sorted(set(recs))
    order = np.random.default_rng(seed).permutation(len(names))
    return {names[j]: i % k for i, j in enumerate(order)}


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "hr_dataset"
    test = test_recordings(build_dataset(folder, 1.0)["rec"])
    print(f"{'Window':>7}{'Windows':>9}{'Pre / post / baseline':>24}"
          f"{'Recordings':>12}{'Bouts':>7}{'Test windows':>14}")
    for T in WINDOW_LENGTHS:
        d = build_dataset(folder, T)
        counts = " / ".join(str(np.sum(d["y"] == c)) for c in (1, 2, 0))
        print(f"{T:>5g} s{len(d['y']):>9}{counts:>24}{len(set(d['rec'])):>12}"
              f"{d['n_bouts']:>7}{np.isin(d['rec'], list(test)).sum():>14}")
