"""Data loading, transit search (Box Least Squares) and signal classification."""
import numpy as np
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter
from sklearn.ensemble import RandomForestClassifier

LABELS = ["Planet-like transit", "Eclipsing binary", "No clear transit"]
BINS = 100


def demo_curve(seed=7):
    """Made-up star with a planet: period 3.2 days, depth 1%."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, 27, 10 / 1440)
    f = 1 + rng.normal(0, 0.002, t.size) + 0.001 * np.sin(2 * np.pi * t / 9)
    f[np.abs((t - 1.0 + 1.6) % 3.2 - 1.6) < 0.06] -= 0.01
    return t, f


def load_tess(name):
    """Download one sector of real TESS data from NASA's MAST archive."""
    import lightkurve as lk

    found = lk.search_lightcurve(name, author="SPOC", exptime=120)
    if len(found) == 0:
        raise ValueError(f"No TESS light curve found for '{name}'.")
    lc = found[0].download().remove_nans().normalize()
    return np.asarray(lc.time.value, float), np.asarray(lc.flux.value, float)


def clean(t, f, window=1.0):
    """Remove slow trends and upward spikes, but keep the dips."""
    cadence = np.median(np.diff(t))
    size = max(3, int(window / cadence) | 1)
    flat = np.empty_like(f)
    gaps = np.where(np.diff(t) > 0.2)[0] + 1
    for idx in np.split(np.arange(t.size), gaps):
        flat[idx] = f[idx] / median_filter(f[idx], size=size, mode="reflect")
    noise = 1.4826 * np.median(np.abs(flat - 1))
    keep = flat < 1 + 5 * noise
    return t[keep], flat[keep]


def bin_curve(t, f, width=10 / 1440):
    keys = np.floor((t - t[0]) / width).astype(int)
    _, index, count = np.unique(keys, return_inverse=True, return_counts=True)
    return np.bincount(index, t) / count, np.bincount(index, f) / count


def fold(t, f, period, t0):
    """Stack all orbits. The transit lands at phase 0.25."""
    phase = ((t - t0) / period + 0.25) % 1
    index = np.minimum((phase * BINS).astype(int), BINS - 1)
    count = np.bincount(index, minlength=BINS)
    total = np.bincount(index, f - np.median(f), minlength=BINS)
    noise = 1.4826 * np.median(np.abs(f - np.median(f)))
    z = total / np.maximum(count, 1) / (noise / np.sqrt(np.maximum(count, 1)))
    return phase, z


def train_model(n=6000, seed=0):
    """Train on simulated folded signals (planet, binary star, noise)."""
    rng = np.random.default_rng(seed)
    x = (np.arange(BINS) + 0.5) / BINS
    X, y = [], []
    for i in range(n):
        label = i % 3
        z = rng.normal(0, 1, BINS)
        strength = 10 ** rng.uniform(0.8, 2.3)
        width = rng.uniform(0.02, 0.12)
        d = np.abs(x - 0.25)
        if label == 0:  # flat-bottomed dip
            z -= strength * np.clip((width / 2 - d) / (0.2 * width), 0, 1)
        elif label == 1:  # V-shaped dip plus a second eclipse
            second = np.abs(x - 0.75)
            z -= strength * np.clip(1 - d / (width / 2), 0, 1)
            z -= strength * rng.uniform(0.15, 0.9) * np.clip(1 - second / (width / 2), 0, 1)
        else:  # star variability or a weak chance dip
            z += rng.uniform(0, 8) * np.sin(2 * np.pi * (rng.integers(1, 3) * x + rng.random()))
            z[d < width / 2] -= rng.uniform(0, 4)
        X.append(np.arcsinh(z / 3))
        y.append(label)
    return RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=seed).fit(X, y)


def analyze(t, f, model):
    t, f = bin_curve(t, f)
    baseline = t.max() - t.min()
    p_min, p_max = 0.3, min(baseline / 2, 30)
    if p_max <= p_min:
        raise ValueError("Not enough observations to search for a period.")
    periods = 1 / np.arange(1 / p_max, 1 / p_min, 0.04 / baseline**2)
    noise = 1.4826 * np.median(np.abs(f - np.median(f)))
    bls = BoxLeastSquares(t, f, np.full(t.size, noise))
    power = bls.power(periods, np.linspace(0.02, 0.2, 10), objective="snr")
    best = int(np.argmax(power.power))
    period, duration = float(power.period[best]), float(power.duration[best])
    t0 = float(power.transit_time[best])
    stats = bls.compute_stats(period, duration, t0)
    odd, even = stats["depth_odd"], stats["depth_even"]
    phase, z = fold(t, f, period, t0)
    probs = model.predict_proba([np.arcsinh(z / 3)])[0]
    snr = float(power.depth_snr[best])
    transits = int(np.sum(np.asarray(stats["per_transit_count"]) > 0))
    label = LABELS[int(np.argmax(probs))] if snr >= 7 else LABELS[2]
    return {
        "period": period,
        "depth": float(power.depth[best]),
        "snr": snr,
        "transits": transits,
        "odd_even": float(abs(odd[0] - even[0]) / np.hypot(odd[1], even[1])),
        "label": label,
        "probs": dict(zip(LABELS, probs.tolist())),
        "reliable": snr >= 7 and transits >= 3,
        "phase": phase,
        "flux": f,
    }
