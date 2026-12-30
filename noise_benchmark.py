"""Noise-tolerance benchmark (Figure 8C, Figure S9, Table S1). Put this file and noise_tolerant_features.py
in the repository folder, then run:  python noise_benchmark.py
Needs numpy, pandas, scipy, scikit-learn, dcor."""
import os
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import data_trans_add_inflection as five, data_trans_add_inflection_extended as nine
from noise_tolerant_features import extract_features

HERE = os.path.dirname(os.path.abspath(__file__))
read = lambda f: pd.read_csv(os.path.join(HERE, f), header=None).values.astype(float)
LEVELS = [0, .0005, .001, .002, .005, .01, .02, .05]


def add_noise(z, p, seed):
    m = np.hypot(z[:, :60], z[:, 60:])
    return z + p * np.hstack([m, m]) * np.random.default_rng(seed).standard_normal(z.shape)


def original(z, module, n):
    def f(q):
        r = module.data_transforming(q[:, :60], q[:, 60:], 120, pd.DataFrame(np.zeros(len(q))))[0]
        return np.nan_to_num(r)[:, :n]
    try:
        return f(z)
    except Exception:                       # original code stops on a few very noisy spectra: those rows become zeros
        out = np.zeros((len(z), n))
        for i in range(len(z)):
            try: out[i] = f(np.vstack([z[i], z[i]]))[0]
            except Exception: pass
        return out


def benchmark(z, y, depth, n_segments, module, seeds, splits=10):
    parts = [train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=s) for s in range(splits)]
    rows, clean = [], None
    for p in LEVELS:
        for s in range(seeds if p else 1):
            q = add_noise(z, p, s)
            x = {'original': original(q, module, 2 + 2 * n_segments), 'noise-tolerant': extract_features(q, n_segments), 'raw': q}
            clean = clean or x
            for k, a in x.items():
                for tr, te in parts:
                    t = lambda b: 100 * DecisionTreeClassifier(max_depth=depth, random_state=0).fit(b[tr], y[tr]).score(a[te], y[te])
                    rows.append((100 * p, k, t(a), t(clean[k])))
    d = pd.DataFrame(rows, columns=['noise_%', 'input', 'same_noise_training', 'clean_training'])
    return d.groupby(['noise_%', 'input']).agg(['mean', 'std']).round(1)


if __name__ == '__main__':
    lab = read('Labels_small_dataset.csv')[:, 0]
    z5 = np.vstack([read('normalized_EIS_set1.csv'), read('normalized_EIS_set2.csv')])
    print('Five ECMs\n', benchmark(z5, np.r_[lab, lab], 4, 5, five, seeds=5).to_string())
    z9, y9 = read('Impedance_9ECMs.csv'), read('Labels_9ECMs.csv')[:, 0]
    flip = z9[:, 60:].mean(1) < 0           # Types 6-9 are stored as Z'', Types 1-5 as -Z''
    z9[flip, 60:] *= -1
    print('Nine ECMs\n', benchmark(z9, y9, 6, 9, nine, seeds=3).to_string())
