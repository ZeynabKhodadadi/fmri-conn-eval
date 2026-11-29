
"""
"""
import numpy as np
import matplotlib.pyplot as plt
import os

# =============================================================================
# 1. No RF (All features)
path_rbf_norf = 
path_lin_norf = 

# 2. Random Forest (RF)
path_rbf_rf   = 
path_lin_rf   = 

# 3. Group Mean Difference (GMD)
path_lin_gmd  = 
path_rbf_gmd  = 

# 
output_dir = 
os.makedirs(output_dir, exist_ok=True)

# =============================================================================
def load_roc_data(file_path):
    if os.path.exists(file_path):
        data = np.load(file_path)
        return data['fpr'], data['tpr'], data['auc']
    else:
        print(f"[error] not find: {file_path}")
        return None, None, None

fpr_rbf_norf, tpr_rbf_norf, auc_rbf_norf = load_roc_data(path_rbf_norf)
fpr_lin_norf, tpr_lin_norf, auc_lin_norf = load_roc_data(path_lin_norf)
fpr_rbf_rf,   tpr_rbf_rf,   auc_rbf_rf   = load_roc_data(path_rbf_rf)
fpr_lin_rf,   tpr_lin_rf,   auc_lin_rf   = load_roc_data(path_lin_rf)
fpr_lin_gmd,  tpr_lin_gmd,  auc_lin_gmd  = load_roc_data(path_lin_gmd)
fpr_rbf_gmd,  tpr_rbf_gmd,  auc_rbf_gmd  = load_roc_data(path_rbf_gmd)


# =============================================================================
plt.figure(figsize=(9, 7))

# 
if fpr_rbf_norf is not None:
    plt.plot(fpr_rbf_norf, tpr_rbf_norf, color='purple', lw=2, label=f'RBF-SVM (NO_RF) — AUC={auc_rbf_norf:.3f}')

if fpr_lin_norf is not None:
    plt.plot(fpr_lin_norf, tpr_lin_norf, color='saddlebrown', lw=2, label=f'Linear SVM (NO_RF) — AUC={auc_lin_norf:.3f}')

if fpr_rbf_rf is not None:
    plt.plot(fpr_rbf_rf, tpr_rbf_rf, color='forestgreen', lw=2, label=f'RBF-SVM + RF — AUC={auc_rbf_rf:.3f}')

if fpr_lin_rf is not None:
    plt.plot(fpr_lin_rf, tpr_lin_rf, color='darkorange', lw=2, label=f'Linear SVM + RF — AUC={auc_lin_rf:.3f}')

if fpr_lin_gmd is not None:
    plt.plot(fpr_lin_gmd, tpr_lin_gmd, color='crimson', lw=2, label=f'Linear SVM + GMD — AUC={auc_lin_gmd:.3f}')

if fpr_rbf_gmd is not None:
    plt.plot(fpr_rbf_gmd, tpr_rbf_gmd, color='dodgerblue', lw=2, label=f'RBF-SVM + GMD — AUC={auc_rbf_gmd:.3f}')

# (Chance)
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Chance')

# 
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])

# 
plt.xlabel("False Positive Rate", fontweight='bold', fontsize=11)
plt.ylabel("True Positive Rate", fontweight='bold', fontsize=11)
plt.title("Unified ROC — Healthy vs Unhealthy Words (6 Models)", fontweight='bold', pad=15, fontsize=13)
plt.legend(loc="lower right", fontsize=9.5)
plt.grid(True, linestyle='--', alpha=0.7)

# 
save_path = os.path.join(output_dir, "Unified_ROC_6_Models.png")
plt.tight_layout()
plt.savefig(save_path, dpi=300)
print(f"\n[SUCCESS]  ROC plot :\n{save_path}")

plt.show()