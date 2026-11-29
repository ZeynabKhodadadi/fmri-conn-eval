
"""
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    roc_curve, auc,
    precision_recall_curve, average_precision_score,
    confusion_matrix, ConfusionMatrixDisplay,
    balanced_accuracy_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# ===================== BASE DIRECTORY FOR OUTPUTS =====================
BASE_SAVE_DIR = 
os.makedirs(BASE_SAVE_DIR, exist_ok=True)

# ===================== 0) Load & basic prep =====================
file_path = 
df = pd.read_excel(file_path)
df.columns = df.columns.str.strip()

# Remove rows containing missing values or NaNs
df.dropna(inplace=True)

assert 'Label' in df.columns, "Target column 'Label' not found."
drop_cols = [c for c in ['Subject_Condition', 'Label'] if c in df.columns]
X_df = df.drop(columns=drop_cols).select_dtypes(include=[np.number]).copy()
y = df['Label'].values
feature_names = X_df.columns.tolist()

classes_unique = np.unique(y)
class_names = [str(c) for c in classes_unique]
n_classes = len(classes_unique)

print(f"[INFO] Dataset loaded. Subjects: {X_df.shape[0]}, Total Features: {X_df.shape[1]}")

try:
    MAX_TOP_K = int(input(f"Enter the maximum TOP_K to evaluate (e.g., up to {X_df.shape[1]}): "))
except ValueError:
    MAX_TOP_K = X_df.shape[1]
    print(f"[INFO] Invalid input. Defaulting to all features: {MAX_TOP_K}")

master_k_results = []

# ===================== 1) Train/Test split (single, stratified) =====================
min_class = pd.Series(y).value_counts().min()
n_splits = 5 if min_class >= 5 else max(2, int(min_class))
inner_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X_df.values, y, test_size=0.2, stratify=y, random_state=42
)

# ==============================================================================
#                      MAIN LOOP: RUN FULL PIPELINE FOR EACH K
# ==============================================================================
print(f"\n[INFO] >>> STARTING PIPELINE LOOP WITH 4 METRICS FROM K=1 TO {MAX_TOP_K} <<<")

for current_top_k in range(1, MAX_TOP_K + 1):
    
    print(f"\n=======================================================")
    print(f"[INFO] RUNNING PIPELINE FOR TOP_K = {current_top_k}")
    print(f"=======================================================")
    
    SAVE_DIR = os.path.join(BASE_SAVE_DIR, f"K_{current_top_k}")
    os.makedirs(SAVE_DIR, exist_ok=True)

    # ===================== 2) RF pre-filter =====================
    # Initial feature filtering using Random Forest
    rf_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('rf', RandomForestClassifier(n_estimators=600, random_state=42, n_jobs=-1, class_weight='balanced'))
    ])

    rf_pipe.fit(X_train, y_train)
    rf = rf_pipe.named_steps['rf']
    importances = rf.feature_importances_
    idx_sorted = np.argsort(importances)[::-1]

    TOP_K_eff = min(current_top_k, X_train.shape[1])
    top_idx = idx_sorted[:TOP_K_eff]
    feat_names_rf = [feature_names[i] for i in top_idx]

    # --- Plot RF importances
    plt.figure(figsize=(10, 6))
    top_to_show = min(20, TOP_K_eff)
    if top_to_show > 0:
        plt.barh(range(top_to_show), importances[top_idx[:top_to_show]][::-1])
        plt.yticks(range(top_to_show), [feat_names_rf[:top_to_show][::-1][i] for i in range(top_to_show)])
    plt.xlabel("RF Feature Importance")
    plt.title(f"Top-{top_to_show} Feature Importances (RandomForest)")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "rf_top_importances.png"), dpi=300)
    plt.close()

    #
    X_train_rf = X_train[:, top_idx]
    X_test_rf  = X_test[:,  top_idx]

    # ===================== 3) Pipeline & 4-Metric Evaluator (RBF) =====================
    svc_pipe_fast = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('clf', SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42))
    ])

    def evaluate_current_step(Xtr, ytr, Xte, yte, current_idx):
        """Simultaneously calculate all 4 metrics (Train CV and Test) for the RBF model"""
        cv_results = cross_validate(
            svc_pipe_fast, Xtr[:, current_idx], ytr, 
            cv=inner_cv, 
            scoring=['accuracy', 'balanced_accuracy'], 
            n_jobs=-1
        )
        cv_acc_train = cv_results['test_accuracy'].mean()
        cv_bal_train = cv_results['test_balanced_accuracy'].mean()
        
        svc_pipe_fast.fit(Xtr[:, current_idx], ytr)
        preds = svc_pipe_fast.predict(Xte[:, current_idx])
        test_acc = accuracy_score(yte, preds)
        test_bal = balanced_accuracy_score(yte, preds)
        
        return cv_acc_train, cv_bal_train, test_acc, test_bal

    # ===================== 4) Backward elimination (With Balanced Accuracy & Occam's Razor) =====================
    current_idx = list(range(X_train_rf.shape[1]))
    cv_bal_history = []
    remaining_counts = []
    history_records = [] 

    best_cv_bal = -np.inf
    best_idx = current_idx[:]

    print("[INFO] Backward elimination with Balanced Accuracy & 4 Metrics tracking...")
    
    if len(current_idx) == 1:
        cv_acc_tr, cv_bal_tr, test_ac, test_ba = evaluate_current_step(X_train_rf, y_train, X_test_rf, y_test, current_idx)
        current_feature_names = feat_names_rf[current_idx[0]]
        
        cv_bal_history.append(cv_bal_tr)
        remaining_counts.append(1)
        best_cv_bal = cv_bal_tr
        
        history_records.append({
            "Remaining_Features": 1,
            "CV_Train_Accuracy": cv_acc_tr,
            "CV_Train_Balanced_Accuracy": cv_bal_tr,
            "Test_Accuracy": test_ac,
            "Test_Balanced_Accuracy": test_ba,
            "Feature_Names": current_feature_names
        })
    else:
        while len(current_idx) > 1:
            cv_acc_tr, cv_bal_tr, test_ac, test_ba = evaluate_current_step(X_train_rf, y_train, X_test_rf, y_test, current_idx)
            current_feature_names = ", ".join([feat_names_rf[i] for i in current_idx])
            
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
            
            print(f"Remaining {len(current_idx):3d} features -> CV Train Bal: {cv_bal_tr:.4f} | Test Bal: {test_ba:.4f}")

            # Apply Occam's razor (>=) to favor the more parsimonious model on tied balanced accuracy
            if cv_bal_tr >= best_cv_bal - 1e-12:
                best_cv_bal = cv_bal_tr
                best_idx = current_idx[:]

            candidates = []
            for j in current_idx:
                cols = [k_idx for k_idx in current_idx if k_idx != j]
                scores = cross_val_score(
                    svc_pipe_fast, 
                    X_train_rf[:, cols], 
                    y_train, 
                    cv=inner_cv, 
                    scoring='balanced_accuracy', 
                    n_jobs=-1
                )
                candidates.append((j, scores.mean()))
            
            # ---------------------------------------------------------------------
            # TIE-BREAKING RULE: If scores (t[1]) are equal, maximize the feature index (t[0]).
            # Higher index = weaker feature in the initial RF ranking.
            # ---------------------------------------------------------------------
            j_star, s_star = max(candidates, key=lambda t: (t[1], t[0]))

            if s_star >= best_cv_bal - 1e-12:
                best_cv_bal = s_star
                best_idx = [k_idx for k_idx in current_idx if k_idx != j_star]

            current_idx.remove(j_star)

        # Evaluate the last remaining feature
        cv_acc_tr, cv_bal_tr, test_ac, test_ba = evaluate_current_step(X_train_rf, y_train, X_test_rf, y_test, current_idx)
        cv_bal_history.append(cv_bal_tr)
        remaining_counts.append(1)
        
        history_records.append({
            "Remaining_Features": 1,
            "CV_Train_Accuracy": cv_acc_tr,
            "CV_Train_Balanced_Accuracy": cv_bal_tr,
            "Test_Accuracy": test_ac,
            "Test_Balanced_Accuracy": test_ba,
            "Feature_Names": feat_names_rf[current_idx[0]]
        })
        
        print(f"Remaining   1 features -> CV Train Bal: {cv_bal_tr:.4f} | Test Bal: {test_ba:.4f}")
        if cv_bal_tr >= best_cv_bal - 1e-12:
            best_cv_bal = cv_bal_tr
            best_idx = current_idx[:]

    # Save the 4-metric history for this K to Excel and CSV
    df_history = pd.DataFrame(history_records)
    df_history.to_excel(os.path.join(SAVE_DIR, f"Elimination_History_K_{current_top_k}_4Metrics.xlsx"), index=False)
    df_history.to_csv(os.path.join(SAVE_DIR, f"Elimination_History_K_{current_top_k}_4Metrics.csv"), index=False)

    # ===================== 5) Final fits (GridSearch ONLY ONCE on Best Subset) =====================
    print("\n[INFO] Running GridSearch on the final Best-CV subset (RBF)...")
    param_grid = {
        'clf__C': [1, 10, 100],
        'clf__gamma': ['scale', 'auto', 1e-3, 1e-2]
    }
    
    svc_pipe_tune = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('clf', SVC(kernel='rbf', probability=True, random_state=42))
    ])

    # Execute GridSearch at the end on the best subset using both metrics
    final_best = GridSearchCV(
        svc_pipe_tune, param_grid, cv=inner_cv, 
        scoring=['accuracy', 'balanced_accuracy'], 
        refit='balanced_accuracy', 
        n_jobs=-1, verbose=0
    )
    final_best.fit(X_train_rf[:, best_idx], y_train)
    
    # Extract the CV scores of the best estimator
    best_index_gs = final_best.best_index_
    final_cv_acc = final_best.cv_results_['mean_test_accuracy'][best_index_gs]
    final_cv_bal = final_best.cv_results_['mean_test_balanced_accuracy'][best_index_gs]
    
    best_fitted = final_best.best_estimator_
    y_pred_best = best_fitted.predict(X_test_rf[:, best_idx])
    
    test_acc_best = accuracy_score(y_test, y_pred_best)
    bal_acc_best = balanced_accuracy_score(y_test, y_pred_best)
    best_feature_names_str = ", ".join([feat_names_rf[i] for i in best_idx])
    
    # === Display the number of remaining features in the console ===
    print(f"---> FINAL K={current_top_k} | Best Subset Remaining Features: {len(best_idx)} | Best CV Bal Acc (Train): {final_cv_bal:.4f} | Test Bal Acc: {bal_acc_best:.4f}")

    master_k_results.append({
        "Input_TOP_K": current_top_k,
        "#Features (Best-CV subset)": len(best_idx),
        "Train Acc": final_cv_acc,
        "Train Bal Acc": final_cv_bal,
        "Test Acc": test_acc_best,
        "Test Bal Acc": bal_acc_best,
        "Best_Feature_Names": best_feature_names_str
    })

    # ===================== 6) Plot CV Balanced Accuracy vs #Features =====================
    plt.figure(figsize=(8,5))
    plt.plot(remaining_counts, cv_bal_history, marker='o', label='CV Train Balanced Accuracy (RBF)')
    plt.gca().invert_xaxis()
    plt.xlabel("Number of Remaining Features")
    plt.ylabel("CV Train Balanced Accuracy")
    plt.title(f"SVM-RBF + RF — CV Train Balanced Accuracy vs Remaining Features (K={current_top_k})")
    plt.grid(True)
    best_count = len(best_idx)
    if best_count in remaining_counts:
        i_best = remaining_counts.index(best_count)
        plt.scatter([remaining_counts[i_best]], [cv_bal_history[i_best]], s=120, marker='*', label='Best-CV subset', zorder=3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "cv_bal_accuracy_vs_features.png"), dpi=300)
    plt.close()

    # ===================== 7) ROC / PR / Confusion Matrix =====================
    def plot_roc_pr_cm_rbf(best_estimator, Xte, yte, save_dir, title_prefix="Best-CV subset"):
        y_pred = best_estimator.predict(Xte)
        unique_classes = np.unique(yte)
        n_cls = len(unique_classes)

        cm = confusion_matrix(yte, y_pred, labels=unique_classes)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[str(c) for c in unique_classes])
        fig_cm, ax_cm = plt.subplots(figsize=(5.8, 5))
        disp.plot(ax=ax_cm, cmap="Blues", values_format="d", colorbar=False)
        ax_cm.set_title(f"{title_prefix} — CM (K={current_top_k})")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=300)
        plt.close()

        scores = best_estimator.predict_proba(Xte)

        if n_cls == 2:
            pos_label = unique_classes.max()
            if scores.ndim == 1:
                s = scores
            else:
                idx_pos = list(unique_classes).index(pos_label)
                s = scores[:, idx_pos]

            fpr, tpr, _ = roc_curve(yte, s, pos_label=pos_label)
            roc_auc = auc(fpr, tpr)
            plt.figure(figsize=(6,5))
            plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
            plt.plot([0,1], [0,1], linestyle='--')
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"{title_prefix} — ROC Curve (K={current_top_k})")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, "roc_curve.png"), dpi=300)
            plt.close()

            prec, rec, _ = precision_recall_curve(yte, s, pos_label=pos_label)
            ap = average_precision_score(yte, s, pos_label=pos_label)
            plt.figure(figsize=(6,5))
            plt.plot(rec, prec, label=f"AP = {ap:.3f}")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title(f"{title_prefix} — PR Curve (K={current_top_k})")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, "pr_curve.png"), dpi=300)
            plt.close()
        else:
            Y_bin = label_binarize(yte, classes=unique_classes)
            S = scores if scores.ndim == 2 else np.column_stack([scores]*len(unique_classes))

            plt.figure(figsize=(6,5))
            for i in range(len(unique_classes)):
                fpr, tpr, _ = roc_curve(Y_bin[:, i], S[:, i])
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, alpha=0.5, label=f"class {unique_classes[i]} (AUC={roc_auc:.3f})")
            plt.plot([0,1], [0,1], linestyle='--')
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"{title_prefix} — ROC (OvR) (K={current_top_k})")
            plt.legend(fontsize=8)
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, "roc_curve_ovr.png"), dpi=300)
            plt.close()

            plt.figure(figsize=(6,5))
            for i in range(len(unique_classes)):
                prec, rec, _ = precision_recall_curve(Y_bin[:, i], S[:, i])
                ap = average_precision_score(Y_bin[:, i], S[:, i])
                plt.plot(rec, prec, alpha=0.5, label=f"class {unique_classes[i]} (AP={ap:.3f})")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title(f"{title_prefix} — PR (OvR) (K={current_top_k})")
            plt.legend(fontsize=8)
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, "pr_curve_ovr.png"), dpi=300)
            plt.close()

    plot_roc_pr_cm_rbf(best_fitted, X_test_rf[:, best_idx], y_test, save_dir=SAVE_DIR)

    # ===================== Standalone ROC Array =====================
    # In the RBF model, predict_proba is used to get continuous values for plotting the ROC curve
    proba = best_fitted.predict_proba(X_test_rf[:, best_idx])
    unique_classes = np.unique(y_test)

    if len(unique_classes) == 2:
        pos_label = unique_classes.max()
        if proba.ndim == 2:
            idx_pos = list(unique_classes).index(pos_label)
            scores_vec = proba[:, idx_pos]
        else:
            scores_vec = proba
        fpr, tpr, _ = roc_curve(y_test, scores_vec, pos_label=pos_label)
        roc_auc = auc(fpr, tpr)
    else:
        Y_bin = label_binarize(y_test, classes=unique_classes)
        S = proba if proba.ndim == 2 else np.column_stack([proba]*len(unique_classes))
        fpr, tpr, _ = roc_curve(Y_bin.ravel(), S.ravel())
        roc_auc = auc(fpr, tpr)

    np.savez(os.path.join(SAVE_DIR, "roc_results_rbf_rf.npz"), fpr=fpr, tpr=tpr, auc=roc_auc, classes=unique_classes)

    plt.figure(figsize=(7,6))
    plt.plot(fpr, tpr, label=f"RBF + RF (AUC={roc_auc:.3f})")
    plt.plot([0,1], [0,1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Standalone ROC — RBF + RF (K={current_top_k})")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "roc_rbf_rf.png"), dpi=300)
    plt.close()

# ==============================================================================
#                      END OF LOOP: EXPORT SUMMARY TABLE
# ==============================================================================
print(f"\n[INFO] >>> K-LOOP FINISHED. SAVING MASTER RESULTS <<<")

df_master = pd.DataFrame(master_k_results)

csv_out = os.path.join(BASE_SAVE_DIR, "... .csv")
excel_out = os.path.join(BASE_SAVE_DIR, "... .xlsx")

df_master.to_csv(csv_out, index=False)
df_master.to_excel(excel_out, index=False)

print(f"[INFO] Summary Table (CSV) saved to:   {csv_out}")
print(f"[INFO] Summary Table (Excel) saved to: {excel_out}")