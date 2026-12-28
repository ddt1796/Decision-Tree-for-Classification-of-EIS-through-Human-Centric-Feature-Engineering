import numpy as np
import pandas as pd
from scipy import interpolate
from scipy.signal import argrelmin, argrelmax
from scipy.stats import pearsonr
import dcor


def data_transforming(total_real, total_imag, num_newdata, total_ans):
    """
    Transforms raw EIS real and imaginary impedance spectra via quadratic interpolation,
    flips them, and extracts geometric/statistical feature vectors (max/min counts, 
    inflection points, and segmented Pearson/Distance correlations).
    """
    num_samples = len(total_real)
    
    # Initialize arrays for interpolation
    x_new = np.zeros((num_samples, total_real.shape[1]))
    xnew = np.zeros((num_samples, num_newdata))
    ynew = np.zeros((num_samples, num_newdata))
    xx = np.zeros((num_samples, num_newdata))

    # 1. Quadratic Interpolation & Flipping
    for ii in range(num_samples):
        x_new[ii] = np.linspace(total_real[ii, 0], total_real[ii, 59], total_real.shape[1])
        xnew[ii] = np.linspace(total_real[ii, 0], total_real[ii, 59], num_newdata)
        
        f_imag = interpolate.interp1d(x_new[ii], total_imag[ii], kind='quadratic')
        ynew[ii] = f_imag(xnew[ii])
        
        f_real = interpolate.interp1d(x_new[ii], total_real[ii], kind='quadratic')
        xx[ii] = f_real(xnew[ii])
        
    ynew = np.flip(ynew, axis=1)
    xx = np.flip(xx, axis=1)
    
    # Optional color mapping setup (if required downstream)
    color_dict = {1: 'black', 2: 'red', 3: 'blue', 4: 'green', 5: 'pink'}
    cc = total_ans.replace(color_dict)

    num_data = len(xx)
    max_segment = 5
    
    # Feature matrix initialization: 2 (counts) + max_segment*2 (correlations) + extra slots = 12 total features
    Z_feature = np.zeros((num_data, 2 + max_segment * 2 + 2))
    Z_feature.fill(0)
    
    Z_dist = np.zeros(num_data)
    Z_pear = np.zeros(num_data)
    Z_min = np.zeros(num_data)
    Z_max = np.zeros(num_data)
    
    inflection_arrays = []
    max_arrays = []
    min_arrays = []
    tol = 0.2

    # 2. Feature Extraction Loop (Peaks, Valleys, Inflection Points)
    for i in range(num_data):                
        ynew[i, :] = ynew[i, :] / max(ynew[i, :])
        Z_dist[i] = dcor.distance_correlation(xx[i, :], ynew[i, :])
        Z_pear[i], _ = pearsonr(xx[i, :], ynew[i, :])
        
        # Calculate derivatives for inflection points
        dff1 = np.diff(ynew[i, :], 1) / np.diff(xx[i, :], 1)
        dff2 = np.diff(dff1, 1) / np.diff(xx[i, 0:119], 1)
        
        inflection_points = []
        for j in range(1, len(dff2)):
            if dff2[j-1] * dff2[j] < 0 and abs(dff1[j]) < tol:
                inflection_points.append(j)
        inflection_arrays.append(np.asarray(inflection_points, dtype=int))
        
        # Find local min/max using reflection padding
        data = ynew[i, :]
        radius = 2
        new_data = np.pad(data, radius, mode='reflect')
        
        min_array = argrelmin(new_data, order=1)[0] - radius
        idx = 0
        while idx < len(min_array):
            if min_array[idx] < 0:
                min_array = np.delete(min_array, idx)
            else:
                idx += 1
        if min_array[-1] >= num_newdata:
            min_array = np.delete(min_array, -1)
        
        max_array = argrelmax(new_data)[0] - radius
        if max_array[-1] >= num_newdata:
            max_array = np.delete(max_array, -1)
        if max_array[0] < 0:
            max_array = np.delete(max_array, 0)
        
        if len(max_array) != 0:
            max_arrays.append(max_array)
        if len(min_array) != 0:
            min_arrays.append(min_array)
        
        Z_min[i] = len(min_array)
        Z_max[i] = len(max_array)
        Z_feature[i, 0] = len(max_array)
        Z_feature[i, 1] = len(min_array)

    total_arrays = []
    for kk in range(num_data):
        total_arrays.append([max_arrays[kk], min_arrays[kk], inflection_arrays[kk]])

    def filter_elements(arr):
        if len(arr) == 0:
            return arr
        filtered_arr = [arr[0]]
        for i in range(1, len(arr)):
            if arr[i] - arr[i-1] != 1:
                filtered_arr.append(arr[i])
        return np.array(filtered_arr)

    # 3. Segmented Correlation Calculation
    for i in range(num_data): 
        active_arrs = [arr for arr in total_arrays[i] if len(arr) > 0]
        if len(active_arrs) > 0:
            synthesized_elements = np.concatenate(active_arrs)
            synthesized_elements = filter_elements(np.sort(np.array(list(set(synthesized_elements)))))
        else:
            synthesized_elements = np.array([0, num_newdata - 1])

        num_segment = len(synthesized_elements) - 1
            
        for k in range(min(num_segment, max_segment)):
            x = xx[i, synthesized_elements[k]:synthesized_elements[k+1]]
            y = ynew[i, synthesized_elements[k]:synthesized_elements[k+1]]
            if len(x) > 1 and len(y) > 1:
                try:
                    p_val, _ = pearsonr(x, y)
                    Z_feature[i, 2*k + 2] = p_val
                except Exception:
                    Z_feature[i, 2*k + 2] = 0.0
                try:
                    Z_feature[i, 2*k + 3] = dcor.distance_correlation(x, y)
                except Exception:
                    Z_feature[i, 2*k + 3] = 0.0

    # Clean up NaNs and construct raw features DataFrame
    Z_feature[np.isnan(Z_feature)] = 5
    df_feature = pd.DataFrame(Z_feature)
    df_law_feature = np.concatenate((df_feature, xx, ynew), axis=1)

    return Z_feature[:, :12], xx, ynew