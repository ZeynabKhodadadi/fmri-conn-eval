
"""
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
from sklearn.svm import SVC

# ===================== BASE DIRECTORY SETUP =====================
DATA_DIR =
SAVE_DIR = 
os.makedirs(SAVE_DIR, exist_ok=True)

# Using the RAW dataset (all 153 features), not the pre-filtered one
INPUT_FILE = os.path.join(DATA_DIR, "...")
OUTPUT_CSV_ML = os.path.join(DATA_DIR, "...")
OUTPUT_EXCEL_ML = os.path.join(DATA_DIR, "...")
OUTPUT_SUMMARY_EXCEL = os.path.join(DATA_DIR, "...")

# ===================== 0) LOAD & PREPROCESSING =====================
print(f"[INFO] Loading data from {INPUT_FILE}...")
df = pd.read_excel(INPUT_FILE)
df.columns = df.columns.str.strip()
df.dropna(inplace=True)

possible_labels = ['label', 'Label', 'class', 'Class', 'target', 'Condition']
label_col = next((col for col in possible_labels if col in df.columns), None)

if not label_col:
    raise ValueError("[ERROR] Label column not found.")

drop_cols = [c for c in ['Subject_Condition', label_col] if c in df.columns]
X_df = df.drop(columns=drop_cols).select_dtypes(include=[np.number]).copy()
y = df[label_col].values
all_feature_names = X_df.columns.tolist()

print(f"[INFO] Dataset loaded successfully. Subjects: {X_df.shape[0]}, Total Features: {X_df.shape[1]}")

# ===================== 1) TRAIN/TEST SPLIT (PREVENT DATA LEAKAGE) =====================
min_class = pd.Series(y).value_counts().min()
n_splits = 5 if min_class >= 5 else max(2, int(min_class))
inner_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

# Strictly hold out 20% of data for final testing
X_train_full, X_test_full, y_train, y_test = train_test_split(
    X_df.values, y, test_size=0.2, stratify=y, random_state=42
)

# ===================== 2) FEATURE SELECTION (STRICTLY ON TRAIN DATA) =====================
print("[INFO] Performing Feature Selection strictly on Training Data...")
# Create a temporary DataFrame for the Train set to calculate group means
train_df = pd.DataFrame(X_train_full, columns=all_feature_names)
train_df['LABEL_TEMP'] = y_train

healthy_data = train_df[train_df['LABEL_TEMP'] == 0].drop(columns=['LABEL_TEMP'])
unhealthy_data = train_df[train_df['LABEL_TEMP'] == 1].drop(columns=['LABEL_TEMP'])

mean_healthy = healthy_data.mean()
mean_unhealthy = unhealthy_data.mean()
abs_diff = np.abs(mean_healthy - mean_unhealthy)

# Extract Top 30
top_n = 30
sorted_features = abs_diff.sort_values(ascending=False)
top_features_list = sorted_features.head(top_n).index.tolist()
top_features_indices = [all_feature_names.index(f) for f in top_features_list]

# Filter X_train and X_test to keep only the top 30 features
X_train = X_train_full[:, top_features_indices]
X_test = X_test_full[:, top_features_indices]

# ===================== 3) EXPORT DATASETS & SUMMARY EXCEL =====================
non_feature_cols = [col for col in df.columns if col not in all_feature_names]
final_cols = [col for col in df.columns if col in non_feature_cols or col in top_features_list]
df_ml_ready = df[final_cols].copy()

df_ml_ready.to_csv(OUTPUT_CSV_ML, index=False)
df_ml_ready.to_excel(OUTPUT_EXCEL_ML, index=False)
print(f"[SUCCESS] Top 30 ML Datasets saved in {DATA_DIR}")

# Create Summary Statistics Excel
writer = pd.ExcelWriter(OUTPUT_SUMMARY_EXCEL, engine='openpyxl')
summary_data = {
    'Rank': range(1, top_n + 1),
    'Feature_ROI_Connection': top_features_list,
    'Absolute_Mean_Difference_Train': sorted_features.head(top_n).values,
    'Healthy_Mean_Train_Class0': mean_healthy[top_features_list].values,
    'Unhealthy_Mean_Train_Class1': mean_unhealthy[top_features_list].values
}
df_summary = pd.DataFrame(summary_data)
df_summary.to_excel(writer, sheet_name='Summary_Stats', index=False)

# Styling
workbook = writer.book
header_font = Font(bold=True, color='FFFFFF')
header_fill = PatternFill(start_color='2C3E50', end_color='2C3E50', fill_type='solid')
thin_border = Border(left=Side(style='thin', color='BDC3C7'), right=Side(style='thin', color='BDC3C7'), 
                     top=Side(style='thin', color='BDC3C7'), bottom=Side(style='thin', color='BDC3C7'))

ws = workbook['Summary_Stats']
for cell in ws[1]:
    cell.font = header_font
    cell.fill = header_fill
    cell.alignment = Alignment(horizontal='center', vertical='center')
    cell.border = thin_border
    
for row in ws.iter_rows(min_row=2):
    for cell in row:
        cell.border = thin_border
        cell.alignment = Alignment(horizontal='center')
        if isinstance(cell.value, float):
            cell.number_format = '0.0000'
        
for column in ws.columns:
    column_letter = column[0].column_letter
    max_length = max((len(str(cell.value)) for cell in column if cell.value), default=0)
    ws.column_dimensions[column_letter].width = (max_length + 2)
    
ws.freeze_panes = 'A2'
writer.close()
print(f"[SUCCESS] Summary Statistics (calculated on Train set) saved: {OUTPUT_SUMMARY_EXCEL}")

# ===================== 4) PIPELINE & GRID SEARCH (RBF KERNEL) =====================
svc_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('clf', SVC(kernel='rbf', probability=True, random_state=42))
])

# RBF specific hyperparameter grid
param_grid = {
    'clf__C': [0.1, 1.0, 10.0, 100.0],
    'clf__gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1.0]
}

print("\n[INFO] Running GridSearchCV for RBF SVM to find optimal hyperparameters...")
grid_search = GridSearchCV(
    estimator=svc_pipe,
    param_grid=param_grid,
    cv=inner_cv,
    scoring='balanced_accuracy',
    n_jobs=-1,
    refit=True
)

grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_
print(f"[INFO] Best RBF Hyperparameters found: {grid_search.best_params_}")

# ===================== 5) FINAL EVALUATION =====================
cv_results = cross_validate(
    best_model, X_train, y_train, 
    cv=inner_cv, 
    scoring=['accuracy', 'balanced_accuracy'], 
    n_jobs=-1
)
cv_acc_train = cv_results['test_accuracy'].mean()
cv_bal_train = cv_results['test_balanced_accuracy'].mean()

preds = best_model.predict(X_test)
test_acc = accuracy_score(y_test, preds)
test_bal = balanced_accuracy_score(y_test, preds)

cm = confusion_matrix(y_test, preds).astype(int)
tn, fp, fn, tp = cm.ravel()
test_sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
test_specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
test_f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

print("\n--- Evaluation Results ---")
print(f"CV Train Accuracy: {cv_acc_train:.4f} | CV Train Balanced Acc: {cv_bal_train:.4f}")
print(f"Test Accuracy:     {test_acc:.4f} | Test Balanced Acc:     {test_bal:.4f}")
print(f"Test Sensitivity:  {test_sensitivity:.4f} | Test Specificity:      {test_specificity:.4f}")
print(f"Test F1-Score:     {test_f1:.4f}")
print(f"Confusion Matrix:  TN={tn}, FP={fp}, FN={fn}, TP={tp}")
print("--------------------------\n")

# ===================== 6) EXPORT SVM RESULTS =====================
results_df = pd.DataFrame([{
    "Features_Count": X_train.shape[1],
    "Kernel": "RBF",
    "Best_Params": str(grid_search.best_params_),
    "CV_Train_Accuracy": cv_acc_train,
    "CV_Train_Balanced_Accuracy": cv_bal_train,
    "Test_Accuracy": test_acc,
    "Test_Balanced_Accuracy": test_bal,
    "Test_Sensitivity": test_sensitivity,
    "Test_Specificity": test_specificity,
    "Test_F1_Score": test_f1,
    "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)
}])
excel_out = os.path.join(SAVE_DIR, "SVM_RBF_Final_Results.xlsx")
results_df.to_excel(excel_out, index=False)
print(f"[SUCCESS] Results saved to: {excel_out}")

# ===================== 7) ROC CURVE & CONFUSION MATRIX PLOTS =====================
scores_test = best_model.predict_proba(X_test)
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

plt.figure(figsize=(8,5))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - RBF SVM (Tuned)')
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "ROC_Curve_RBF_Tuned.png"), dpi=300)
plt.close()
np.savez(os.path.join(SAVE_DIR, "roc_results_rbf_tuned.npz"), fpr=fpr, tpr=tpr, auc=roc_auc, classes=unique_classes)

fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Healthy Words', 'Unhealthy Words'])
disp.plot(cmap='Blues', ax=ax, values_format='d')
plt.title('Confusion Matrix - RBF SVM', fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "Confusion_Matrix_RBF_Tuned.png"), dpi=300, bbox_inches='tight')
plt.close()

print("[SUCCESS] ROC plot, Confusion Matrix plot, and data (.npz) successfully saved!")