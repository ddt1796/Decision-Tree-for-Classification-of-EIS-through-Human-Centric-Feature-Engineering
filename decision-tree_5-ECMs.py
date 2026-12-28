import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, MultipleLocator

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

import data_trans_add_inflection

try:
    import dtreeviz
except ImportError:
    dtreeviz = None

# ==============================================================================
# Global figure style: Arial everywhere, one set of font sizes
# ==============================================================================
FS_LABEL = 16    # axis labels
FS_TICK = 14     # tick labels, numbers inside confusion matrices
FS_LEGEND = 13   # legends
FS_TITLE = 16    # titles (same size as axis labels, regular weight)
SHOW_TITLES = True   # set False to drop the 'Confusion Matrix' titles


plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial'],
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold',
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'axes.grid': False,
    'axes.labelsize': FS_LABEL,
    'axes.titlesize': FS_TITLE,
    'axes.titleweight': 'normal',
    'xtick.labelsize': FS_TICK,
    'ytick.labelsize': FS_TICK,
    'legend.fontsize': FS_LEGEND,
    'axes.unicode_minus': False,
})

CLASS_LABELS = ['Type 1', 'Type 2', 'Type 3', 'Type 4', 'Type 5']
TARGET_NAMES = ['1', '2', '3', '4', '5']


def style_axes(ax, xlabel=None, ylabel=None, title=None):
    ax.tick_params(axis='both', labelsize=FS_TICK)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=FS_LABEL)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=FS_LABEL)
    if title is not None and SHOW_TITLES:
        ax.set_title(title, fontsize=FS_TITLE, fontweight='normal')
    ax.grid(False)


def save_confusion_matrix(y_true, y_pred, path, normalize=None):
    y_true = np.asarray(y_true).ravel()
    disp = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred,
        labels=np.arange(len(CLASS_LABELS)),
        display_labels=CLASS_LABELS,
        cmap=plt.cm.Reds,
        normalize=normalize)
    style_axes(disp.ax_, xlabel='Predicted label', ylabel='True label')
    for t in disp.text_.ravel():              # numbers inside the cells
        t.set_fontsize(FS_TICK)
    if disp.im_.colorbar is not None:
        disp.im_.colorbar.ax.tick_params(labelsize=FS_TICK)
    disp.figure_.tight_layout()
    disp.figure_.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(disp.figure_)


def save_tree(clf, X, y, feature_names, path_svg):
    X_array = np.asarray(X)
    y_array = np.asarray(y).ravel()
    feature_names = list(feature_names)

    class_name_map = dict(enumerate(CLASS_LABELS))
    displayed_class_names = [
        class_name_map.get(label, str(label))
        for label in clf.classes_
    ]

    if hasattr(clf, "feature_names_in_"):
        X_viz = pd.DataFrame(
            X_array,
            columns=clf.feature_names_in_
        )
    else:
        X_viz = pd.DataFrame(
            X_array,
            columns=feature_names
        )

    viz_model = dtreeviz.model(
        clf,
        X_train=X_viz,
        y_train=y_array,
        feature_names=feature_names,
        target_name="Type",
        class_names=displayed_class_names,
    )

    tree_view = viz_model.view(
        orientation="TD",          # top-to-bottom tree
        fancy=True,                # charts rather than plain text boxes
        histtype="barstacked",      # stacked class histograms
        leaftype="pie",             # class-composition pies
        show_node_labels=False,    # hide internal node IDs
        show_root_edge_labels=True,
        fontname="Arial",
        label_fontsize=FS_LABEL,
        ticks_fontsize=FS_TICK,
        title_fontsize=FS_TITLE,
        scale=2.0,
    )

    path_svg = os.path.abspath(os.fspath(path_svg))

    os.makedirs(os.path.dirname(path_svg), exist_ok=True)

    tree_view.save(path_svg)
    print(f"Saved histogram/pie decision tree: {path_svg}")


def save_Nyquist_plot(x, y, path, ax_title=None):
    fig, ax = plt.subplots()
    ax.plot(x, y, ".k")
    style_axes(ax, title=ax_title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ==============================================================================
# Output folder and data
# ==============================================================================
os.chdir(os.path.dirname(os.path.abspath(__file__)))
output_folder = 'results'
os.makedirs(output_folder, exist_ok=True)

total_z1 = pd.read_csv('normalized_EIS_set1.csv', header=None)
total_ans = pd.read_csv('Labels_small_dataset.csv', header=None)
total_z2 = pd.read_csv('normalized_EIS_set2.csv', header=None)

total_ans = total_ans - 1

total_real1 = total_z1.iloc[:, 0:60]
total_imag1 = total_z1.iloc[:, 60:120]
total_real2 = total_z2.iloc[:, 0:60]
total_imag2 = total_z2.iloc[:, 60:120]

# --- Introduce Random Noise Before Transformation ---
noise_level = 0.01  # 1% noise level relative to data variation
np.random.seed(20)  # Seed for reproducibility

# Add Gaussian noise to dataset 1
#total_real1 = total_real1 + np.random.normal(0, noise_level * np.std(total_real1.values), total_real1.shape)
#total_imag1 = total_imag1 + np.random.normal(0, noise_level * np.std(total_imag1.values), total_imag1.shape)

# Add Gaussian noise to dataset 2
#total_real2 = total_real2 + np.random.normal(0, noise_level * np.std(total_real2.values), total_real2.shape)
#total_imag2 = total_imag2 + np.random.normal(0, noise_level * np.std(total_imag2.values), total_imag2.shape)
# ---------------------------------------------------

to_re1 = np.flip(np.asarray(total_real1), axis=1)
to_im1 = np.flip(np.asarray(total_imag1), axis=1)
to_re2 = np.flip(np.asarray(total_real2), axis=1)
to_im2 = np.flip(np.asarray(total_imag2), axis=1)


featuredata1, xnew1, ynew1 = data_trans_add_inflection.data_transforming(np.asarray(total_real1), np.asarray(total_imag1), 120, total_ans)
featuredata2, xnew2, ynew2 = data_trans_add_inflection.data_transforming(np.asarray(total_real2), np.asarray(total_imag2), 120, total_ans)

N_FEATURES = featuredata1.shape[1]
feature_names_x = [
    '#max', 
    '#min', 
    '1st Pearson', '1st Distance', 
    '2nd Pearson', '2nd Distance', 
    '3rd Pearson', '3rd Distance', 
    '4th Pearson', '4th Distance', 
    '5th Pearson', '5th Distance'
]

# ==============================================================================
# Cell 1: train on set 1, test on set 2
# ==============================================================================
model = DecisionTreeClassifier(criterion='gini', random_state=15, ccp_alpha=0)
model.max_depth = 4
model.fit(featuredata1, total_ans)
df_y_tst_pred = model.predict(featuredata2)
acc = accuracy_score(total_ans, df_y_tst_pred)
print(f"Set 1 -> Set 2 accuracy (depth 4): {acc * 100:.2f}%")

save_tree(model, featuredata1, total_ans[0], feature_names_x, os.path.join(output_folder, "set1_trn_depth-4.svg"))

save_confusion_matrix(total_ans, df_y_tst_pred,
                      os.path.join(output_folder, 'confusion_matrix_tst_set2.tiff'))

# Curves of misclassified samples (set 1 curves are plotted for set 2 predictions).
d = pd.Timestamp.now()
pred_arr = np.asarray(df_y_tst_pred)
true_arr = np.asarray(total_ans[0])
for pp in range(5):
    for tt in range(5):
        if pp == tt:
            continue
        idx = np.where((pred_arr == pp) & (true_arr == tt))[0]
        for ss, ll in enumerate(idx, start=1):
            fname = 'set1_trn_set2_tst_tree_wrong_index_plot_%d%d_%d_%d%d.png' % (d.month, d.day, ss, tt + 1, pp + 1)
            save_Nyquist_plot(xnew1[total_ans.index[ll]], ynew1[total_ans.index[ll]], os.path.join(output_folder, fname))

# ==============================================================================
# Cell 2: pooled set 1 + set 2, 80/20 split, depth sweep on engineered features
# ==============================================================================
xdata = np.asarray(pd.DataFrame(np.concatenate((xnew1, xnew2), axis=0)))
ydata = np.asarray(pd.DataFrame(np.concatenate((ynew1, ynew2), axis=0)))
featuredata = pd.DataFrame(np.concatenate((featuredata1, featuredata2), axis=0))
total_ans_all = pd.DataFrame(np.concatenate((total_ans, total_ans), axis=0))

df_x_trn, df_x_tst, df_y_trn, df_y_tst = train_test_split(featuredata, total_ans_all, test_size=0.2, stratify=total_ans_all)

L = 11
acc1 = np.zeros(L)   # validation, features
acc2 = np.zeros(L)   # training, features
model = DecisionTreeClassifier(criterion='gini', random_state=15, ccp_alpha=0)
for ii in range(L):
    model.max_depth = ii + 1
    model.fit(df_x_trn, df_y_trn)
    acc1[ii] = accuracy_score(df_y_tst, model.predict(df_x_tst))
    acc2[ii] = accuracy_score(df_y_trn, model.predict(df_x_trn))

# ==============================================================================
# Cell 3: same depth sweep on raw impedance data
# ==============================================================================
xneww = np.concatenate((to_re1, to_re2), axis=0)
yneww = np.concatenate((to_im1, to_im2), axis=0)
n_real = xneww.shape[1]
n_imag = yneww.shape[1]

feature_names_raw = (
    [f"Z_Re_point_{j}" for j in range(n_real, 0, -1)]
    + [f"Z_Im_point_{j}" for j in range(n_imag, 0, -1)]
)

rawdata = pd.DataFrame(np.concatenate((xneww, yneww), axis=1), columns=feature_names_raw)
print(f"Raw-data input: {rawdata.shape[1]} features")

df_x_trn_raw, df_x_tst_raw, df_y_trn_raw, df_y_tst_raw = train_test_split(rawdata, total_ans_all, test_size=0.2, stratify=total_ans_all)

acc3 = np.zeros(L)   # validation, raw
acc4 = np.zeros(L)   # training, raw
model = DecisionTreeClassifier(criterion='gini', random_state=15,ccp_alpha=0)
for ii in range(L):
    model.max_depth = ii + 1
    model.fit(df_x_trn_raw, df_y_trn_raw)
    acc3[ii] = accuracy_score(df_y_tst_raw, model.predict(df_x_tst_raw))
    acc4[ii] = accuracy_score(df_y_trn_raw, model.predict(df_x_trn_raw))

# Accuracy vs depth
xacc = np.arange(1, L + 1)
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(xacc, acc2 * 100, 'ko-', label='Training (feature)', linewidth=2)
ax.plot(xacc, acc1 * 100, 'go-', label='Validation (feature)', linewidth=2)
ax.plot(xacc, acc4 * 100, 'bo-', label='Training (raw data)', linewidth=2)
ax.plot(xacc, acc3 * 100, 'ro-', label='Validation (raw data)', linewidth=2)
ax.legend(fontsize=FS_LEGEND)
style_axes(ax, xlabel='Depth of the tree', ylabel='Accuracy (%)')
ax.xaxis.set_major_locator(MultipleLocator(1))
fig.tight_layout()
fig.savefig(os.path.join(output_folder, 'accuracy_vs_depth.tiff'), dpi=300, bbox_inches='tight')
plt.close(fig)

# ==============================================================================
# Cell 4: 10 random 80/20 splits at depth 4 (features), confusion matrix of the last split
# ==============================================================================
# --- Feature data 10 splits ---
acc_all = np.zeros(10)
acc_trn_all = np.zeros(10)
for ii in range(10):
    df_x_trn, df_x_tst, df_y_trn, df_y_tst = train_test_split(featuredata, total_ans_all, test_size=0.2, stratify=total_ans_all[0])
    model_feat = DecisionTreeClassifier(criterion='gini', ccp_alpha=0)
    model_feat.max_depth = 4
    model_feat.fit(df_x_trn, df_y_trn)
    df_y_trn_pred = model_feat.predict(df_x_trn)
    df_y_tst_pred = model_feat.predict(df_x_tst)
    acc_trn_all[ii] = accuracy_score(df_y_trn, df_y_trn_pred)
    acc_all[ii] = accuracy_score(df_y_tst, df_y_tst_pred)
acc_trn_avg = np.average(acc_trn_all)
acc_avg = np.average(acc_all)
print(f"Depth 4, 10 random 80/20 splits(Features) - Train Accuracy: {acc_trn_avg * 100:.2f}% (std {np.std(acc_trn_all) * 100:.2f}%)")
print(f"Depth 4, 10 random 80/20 splits(Features) - Test Accuracy: {acc_avg * 100:.2f}% (std {np.std(acc_all) * 100:.2f}%)")

save_confusion_matrix(df_y_trn, df_y_trn_pred, os.path.join(output_folder,'confusion_matrix_feature_data_80-20_train.tiff'))
save_confusion_matrix(df_y_tst, df_y_tst_pred, os.path.join(output_folder,'confusion_matrix_feature_data_80-20.tiff'))

# --- Raw data 10 splits ---
acc_all_raw = np.zeros(10)
acc_trn_raw_all = np.zeros(10)
for ii in range(10):
    df_x_trn_raw, df_x_tst_raw, df_y_trn_raw, df_y_tst_raw = train_test_split(rawdata, total_ans_all, test_size=0.2, stratify=total_ans_all[0])
    model_raw = DecisionTreeClassifier(criterion='gini', ccp_alpha=0)
    model_raw.max_depth = 4
    model_raw.fit(df_x_trn_raw, df_y_trn_raw)
    df_y_trn_raw_pred = model_raw.predict(df_x_trn_raw)
    df_y_tst_raw_pred = model_raw.predict(df_x_tst_raw)
    acc_all_raw[ii] = accuracy_score(df_y_tst_raw, df_y_tst_raw_pred)
    acc_trn_raw_all[ii] = accuracy_score(df_y_trn_raw, df_y_trn_raw_pred)
acc_avg_raw = np.average(acc_all_raw)
acc_trn_avg_raw = np.average(acc_trn_raw_all)
print(f"Depth 4, 10 random 80/20 splits (raw data) - Train Accuracy: {acc_trn_avg_raw * 100:.2f}% (std {np.std(acc_trn_raw_all) * 100:.2f}%)")
print(f"Depth 4, 10 random 80/20 splits (raw data) - Test Accuracy: {acc_avg_raw * 100:.2f}% (std {np.std(acc_all_raw) * 100:.2f}%)")

save_confusion_matrix(df_y_trn_raw, df_y_trn_raw_pred, os.path.join(output_folder, 'confusion_matrix_raw_data_80-20_train.tiff'))
save_confusion_matrix(df_y_tst_raw, df_y_tst_raw_pred, os.path.join(output_folder, 'confusion_matrix_raw_data_80-20.tiff'))
# ==============================================================================
# Cell 5: post-pruning (cost-complexity)
# ==============================================================================
path = model_feat.cost_complexity_pruning_path(df_x_trn, df_y_trn)
ccp_alphas, impurities = path.ccp_alphas, path.impurities
print(ccp_alphas)

clfs = []
for ccp_alpha in ccp_alphas:
    clf = DecisionTreeClassifier(random_state=15, ccp_alpha=ccp_alpha,max_depth=10, criterion='gini')
    clf.fit(df_x_trn, df_y_trn)
    clfs.append(clf)
clfs = clfs[:-1]
ccp_alphas = ccp_alphas[:-1]

node_counts = [c.tree_.node_count for c in clfs]
depth = [c.tree_.max_depth for c in clfs]

train_acc, test_acc = [], []
for c in clfs:
    train_acc.append(accuracy_score(df_y_trn, c.predict(df_x_trn)))
    test_acc.append(accuracy_score(df_y_tst, c.predict(df_x_tst)))

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(ccp_alphas, np.array(train_acc) * 100, 'bo-', label='Training', linewidth=2)
ax.plot(ccp_alphas, np.array(test_acc) * 100, 'ro-', label='Test', linewidth=2)
ax.legend(fontsize=FS_LEGEND)
style_axes(ax, xlabel='ccp alpha', ylabel='Accuracy (%)')
fig.tight_layout()
fig.savefig(os.path.join(output_folder, 'ccp_alpha_pruning.tiff'), dpi=300)
plt.close(fig)

# ==============================================================================
# Cell 6: fixed-alpha pruned tree
# ==============================================================================
clf_ = DecisionTreeClassifier(random_state=15, ccp_alpha=0, max_depth=10, criterion='gini')
clf_.fit(df_x_trn, df_y_trn)
y_train_pred = clf_.predict(df_x_trn)
y_test_pred = clf_.predict(df_x_tst)
print('trn=', accuracy_score(df_y_trn, y_train_pred))
print('tst=', accuracy_score(df_y_tst, y_test_pred))

# ==============================================================================
# Cell 7: depth-4 tree diagrams — engineered features and raw impedance
# ==============================================================================

# Engineered-feature tree from the last feature-data split in Cell 4.
save_tree(
    clf=model_feat,
    X=df_x_trn,
    y=df_y_trn[0],
    feature_names=feature_names_x,
    path_svg=os.path.join(output_folder, "split_8on2.svg"),
)

save_tree(
    clf=model_raw,
    X=df_x_trn_raw,
    y=df_y_trn_raw[0],
    feature_names=feature_names_raw,
    path_svg=os.path.join(output_folder, "split_8on2_raw.svg"),
)
# ==============================================================================
# Cell 8: misclassified samples of the last 80/20 split
# ==============================================================================
d = pd.Timestamp.now()
pred_arr = np.asarray(df_y_tst_pred)
true_arr = np.asarray(df_y_tst).ravel()
wrong_index = []
wrong_rows = []
for pp in range(5):
    for tt in range(5):
        if pp == tt:
            continue
        idx = np.where((pred_arr == pp) & (true_arr == tt))[0]
        for ss, ll in enumerate(idx, start=1):
            orig = df_y_tst.index[ll]
            fname = '8on2_tree_wrong_index_plot_%d%d_%d_%d%d.png' % (d.month, d.day, ss, tt + 1, pp + 1)
            save_Nyquist_plot(xdata[orig], ydata[orig], os.path.join(output_folder, fname))
            wrong_index.append(orig)
            wrong_rows.append(np.asarray(featuredata.loc[orig]))

wrong_index = np.asarray(wrong_index)
wrong_features = np.vstack(wrong_rows) if wrong_rows else np.empty((0, N_FEATURES))
print(f"Misclassified in last split: {len(wrong_index)}; wrong_features shape: {wrong_features.shape}")