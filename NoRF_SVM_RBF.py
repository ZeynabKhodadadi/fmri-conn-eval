
"""
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_curve, auc
from sklearn.svm import SVC

# ===================== BASE DIRECTORY =====================
SAVE_DIR = 
os.makedirs(SAVE_DIR, exist_ok=True)

# ===================== 0) Load & prep =====================
file_path = 
df = pd.read_excel(file_path)
df.columns = df.columns.str.strip()
df.dropna(inplace=True)

drop_cols = [c for c in ['Subject_Condition', 'Label'] if c in df.columns]
X_df = df.drop(columns=drop_cols).select_dtypes(include=[np.number]).copy()
y = df['Label'].values
feature_names = X_df.columns.tolist()

print(f"[INFO] Dataset loaded. Subjects: {X_df.shape[0]}, Features: {X_df.shape[1]}")

# ===================== 1) Train/Test Split =====================
min_class = pd.Series(y).value_counts().min()
n_splits = 5 if min_class >= 5 else max(2, int(min_class))
inner_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X_df.values, y, test_size=0.2, stratify=y, random_state=42
)

# ===================== 2) PIPELINE & EVALUATION FUNCTION (WITH GRIDSEARCH) =====================
svc_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('clf', SVC(kernel='rbf', probability=True, random_state=42))
])

param_grid_rbf = {
    'clf__C': [0.1, 1.0, 10.0, 100.0],
    'clf__gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1.0]
}

def evaluate_current_step(Xtr, ytr, Xte, yte, current_idx):
    """
    Evaluates and returns all 4 key metrics using GridSearchCV.
    """
    grid = GridSearchCV(
        svc_pipe, param_grid_rbf, cv=inner_cv,
        scoring={'accuracy': 'accuracy', 'balanced_accuracy': 'balanced_accuracy'},
        refit='balanced_accuracy', n_jobs=-1
    )
    grid.fit(Xtr[:, current_idx], ytr)
    
    best_idx_grid = grid.best_index_
    cv_acc_train = grid.cv_results_['mean_test_accuracy'][best_idx_grid]
    cv_bal_train = grid.cv_results_['mean_test_balanced_accuracy'][best_idx_grid]
    
    preds = grid.predict(Xte[:, current_idx])
    test_acc = accuracy_score(yte, preds)
    test_bal = balanced_accuracy_score(yte, preds)
    
    return cv_acc_train, cv_bal_train, test_acc, test_bal

# ===================== 3) BACKWARD ELIMINATION WITH GRIDSEARCH =====================
print("\n[INFO] Starting RBF Backward Elimination tracking ALL 4 metrics (GridSearch at every step)...")
current_idx = list(range(X_train.shape[1]))
cv_bal_history = []
remaining_counts = []
history_records = []

best_cv_bal = -np.inf
best_idx = current_idx[:]

while len(current_idx) > 1:
    cv_acc_tr, cv_bal_tr, test_ac, test_ba = evaluate_current_step(X_train, y_train, X_test, y_test, current_idx)
    current_feature_names = ", ".join([feature_names[i] for i in current_idx])
    
    cv_bal_history.append(cv_bal_tr)
    remaining_counts.append(len(current_idx))
    
    history_records.append({
        "Remaining_Features": len(current_idx),
        "CV_Train_Accuracy": cv_acc_tr,
        "CV_Train_Balanced_Accuracy": cv_bal_tr,
        "Test_Accuracy": test_ac,
        "Test_Balanced_Accuracy": test_ba,
        "Feature_Names": current_feature_names
    })
    
    print(f"Remaining {len(current_idx):3d} | CV Train Bal: {cv_bal_tr:.4f} | Test Bal: {test_ba:.4f}")

    if cv_bal_tr >= best_cv_bal - 1e-12:
        best_cv_bal = cv_bal_tr
        best_idx = current_idx[:]

    candidates = []
    for j in current_idx:
        cols = [k for k in current_idx if k != j]
        grid_cand = GridSearchCV(
            svc_pipe, param_grid_rbf, cv=inner_cv, 
            scoring='balanced_accuracy', n_jobs=-1
        )
        grid_cand.fit(X_train[:, cols], y_train)
        candidates.append((j, grid_cand.best_score_))
    
    j_star, s_star = max(candidates, key=lambda t: t[1])
    current_idx.remove(j_star)

cv_acc_tr, cv_bal_tr, test_ac, test_ba = evaluate_current_step(X_train, y_train, X_test, y_test, current_idx)
cv_bal_history.append(cv_bal_tr)
remaining_counts.append(1)

history_records.append({
    "Remaining_Features": 1,
    "CV_Train_Accuracy": cv_acc_tr,
    "CV_Train_Balanced_Accuracy": cv_bal_tr,
    "Test_Accuracy": test_ac,
    "Test_Balanced_Accuracy": test_ba,
    "Feature_Names": feature_names[current_idx[0]]
})

if cv_bal_tr >= best_cv_bal - 1e-12:
    best_cv_bal = cv_bal_tr
    best_idx = current_idx[:]

print(f"\n[INFO] Best subset found has {len(best_idx)} features with CV Train Balanced Acc = {best_cv_bal:.4f}")

# ===================== 4) EXPORT HISTORY TO EXCEL/CSV =====================
df_history = pd.DataFrame(history_records)
excel_out = os.path.join(SAVE_DIR, "Elimination_History_RBF_4_Metrics.xlsx")
csv_out = os.path.join(SAVE_DIR, "Elimination_History_RBF_4_Metrics.csv")

df_history.to_excel(excel_out, index=False)
df_history.to_csv(csv_out, index=False)
print(f"\n[SUCCESS] RBF History with 4 metrics saved to:\n  - {excel_out}\n  - {csv_out}")

# ===================== 5) PLOT: CV BALANCED ACCURACY VS FEATURES =====================
plt.figure(figsize=(8,5))
plt.plot(remaining_counts, cv_bal_history, marker='o', label='CV Train Balanced Accuracy (RBF)')
plt.gca().invert_xaxis()
plt.xlabel("Number of Remaining Features")
plt.ylabel("CV Train Balanced Accuracy")
plt.title("SVM-RBF — CV Train Balanced Accuracy vs Remaining Features")
plt.grid(True)
x_star = len(best_idx)
plt.scatter([x_star], [best_cv_bal], s=120, marker='*', label='Best-CV subset', zorder=3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "cv_bal_accuracy_vs_features_RBF_No_RF.png"), dpi=300)
plt.close()

# ===================== 6) GENERATE .NPZ FILE & PLOT FINAL ROC =====================
grid_final = GridSearchCV(svc_pipe, param_grid_rbf, cv=inner_cv, scoring='balanced_accuracy', n_jobs=-1)
grid_final.fit(X_train[:, best_idx], y_train)
best_model = grid_final.best_estimator_

scores_test = best_model.predict_proba(X_test[:, best_idx])
unique_classes = np.unique(y_test)

if len(unique_classes) == 2:
    pos_label = unique_classes.max()
    scores_vec = scores_test[:, list(unique_classes).index(pos_label)] if scores_test.ndim == 2 else scores_test
    fpr, tpr, _ = roc_curve(y_test, scores_vec, pos_label=pos_label)
    roc_auc = auc(fpr, tpr)
else:
    Y_bin = label_binarize(y_test, classes=unique_classes)
    S = scores_test if scores_test.ndim == 2 else np.column_stack([scores_test]*len(unique_classes))
    fpr, tpr, _ = roc_curve(Y_bin.ravel(), S.ravel())
    roc_auc = auc(fpr, tpr)

# ROC
np.savez(os.path.join(SAVE_DIR, "roc_results_rbf_norf.npz"), fpr=fpr, tpr=tpr, auc=roc_auc, classes=unique_classes)

# ROC
plt.figure(figsize=(7,6))
plt.plot(fpr, tpr, label=f"RBF SVM (No RF) (AUC={roc_auc:.3f})", color='darkorange', lw=2)
plt.plot([0,1], [0,1], linestyle="--", color="gray", lw=2)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Standalone ROC — RBF SVM (No RF)")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "roc_rbf_norf.png"), dpi=300)
plt.close()

print(f"[SUCCESS] RBF ROC data (.npz) and plot (.png) successfully saved!")