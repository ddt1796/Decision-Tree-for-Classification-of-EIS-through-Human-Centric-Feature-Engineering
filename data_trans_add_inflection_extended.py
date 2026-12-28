import numpy as np
from scipy import interpolate
from scipy.signal import argrelmin, argrelmax
from scipy.stats import pearsonr
import dcor


def data_transforming(total_real, total_imag, num_newdata, total_ans):
    total_real = np.asarray(total_real, dtype=float)
    total_imag = np.asarray(total_imag, dtype=float)
    
    num_samples, n_points = total_real.shape
    xnew = np.zeros((num_samples, num_newdata))
    ynew = np.zeros_like(xnew)
    xx = np.zeros_like(xnew)

    # 1. Interpolation coordinate and axis flipping.
    for ii in range(num_samples):
        grid = np.linspace(total_real[ii, 0], total_real[ii, -1], n_points)
        xnew[ii] = np.linspace(total_real[ii, 0], total_real[ii, -1], num_newdata)
        if grid[0] == grid[-1]:
            if not (np.all(total_real[ii] == total_real[ii, 0]) and
                    np.all(total_imag[ii] == total_imag[ii, 0])):
                raise ValueError(f'Row {ii}: equal real endpoints make the original interpolation undefined.')
            xx[ii] = total_real[ii, 0]
            ynew[ii] = total_imag[ii, 0]
        else:
            f_imag = interpolate.interp1d(grid, total_imag[ii], kind='quadratic')
            f_real = interpolate.interp1d(grid, total_real[ii], kind='quadratic')
            ynew[ii] = f_imag(xnew[ii])
            xx[ii] = f_real(xnew[ii])
    ynew = np.flip(ynew, axis=1)
    xx = np.flip(xx, axis=1)

    max_segment = 9
    Z_feature = np.zeros((num_samples, 2 + 2 * max_segment))
    inflection_arrays, max_arrays, min_arrays = [], [], []
    tol = 0.2

    # 2. Extrema and inflection detection.
    for i in range(num_samples):
        scale = np.max(ynew[i])
        if scale != 0:
            ynew[i] = ynew[i] / scale
        # Avoid zero division and invalid derivative comparisons.
        dx = np.diff(xx[i])
        dff1 = np.divide(np.diff(ynew[i]), dx,
                         out=np.full_like(dx, np.nan), where=dx != 0)
        dx2 = np.diff(xx[i, :-1])
        dff2 = np.divide(np.diff(dff1), dx2,
                         out=np.full_like(dx2, np.nan), where=dx2 != 0)
        points = []
        for j in range(1, len(dff2)):
            if dff2[j-1] * dff2[j] < 0 and abs(dff1[j]) < tol:
                points.append(j)
        inflection_arrays.append(np.asarray(points, dtype=int))

        radius = 2
        padded = np.pad(ynew[i], radius, mode='reflect')
        minima = argrelmin(padded, order=1)[0] - radius
        maxima = argrelmax(padded, order=1)[0] - radius
        # Boolean filtering also handles spectra with no extrema safely.
        minima = minima[(minima >= 0) & (minima < num_newdata)]
        maxima = maxima[(maxima >= 0) & (maxima < num_newdata)]
        min_arrays.append(minima)
        max_arrays.append(maxima)
        Z_feature[i, 0] = len(minima)
        Z_feature[i, 1] = len(maxima)

    def filter_elements(arr):
        if len(arr) == 0:
            return arr
        filtered = [arr[0]]
        for j in range(1, len(arr)):
            if arr[j] - arr[j-1] != 1:
                filtered.append(arr[j])
        return np.asarray(filtered, dtype=int)

    # 3. Nine correlation pairs, with zero padding for absent segments.
    for i in range(num_samples):
        arrays = [a for a in (max_arrays[i], min_arrays[i], inflection_arrays[i])
                  if len(a) > 0]
        if arrays:
            boundaries = filter_elements(np.unique(np.concatenate(arrays)))
        else:
            boundaries = np.array([0, num_newdata - 1])
        for k in range(min(len(boundaries)-1, max_segment)):
            start, stop = boundaries[k:k+2]
            x = xx[i, start:stop]
            y = ynew[i, start:stop]
            if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
                continue
            p = float(pearsonr(x, y)[0])
            d = float(dcor.distance_correlation(x, y))
            Z_feature[i, 2*k+2] = p if np.isfinite(p) else 0.0
            Z_feature[i, 2*k+3] = d if np.isfinite(d) else 0.0

    return Z_feature, xx, ynew