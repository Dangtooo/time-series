"""
ResNet for Time Series Classification using tsai
Dataset: feat_197 (PEMS - 7 classes)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


# ---- 1. Load data ----
X_train = pd.read_csv("../data/processed/X_train_feat.csv").values
X_test  = pd.read_csv("../data/processed/X_test_feat.csv").values

# Labels
def load_labels(path):
    with open(path) as f:
        return np.array(f.read().strip().replace('[','').replace(']','').split(), dtype=int)

y_train = load_labels("../data/raw/PEMS_trainlabels")  # 1-7
y_test  = load_labels("../data/raw/PEMS_testlabels")

# Convert to 0-indexed
y_train = y_train - 1
y_test  = y_test - 1

# ---- 2. Scale ----
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ---- 3. Reshape for tsai: (samples, channels, seq_len) ----
# Treat 197 features as a univariate time series of length 197
X_train_3d = X_train.reshape(-1, 1, X_train.shape[1]).astype(np.float32)
X_test_3d  = X_test.reshape(-1, 1, X_test.shape[1]).astype(np.float32)

print(f"X_train: {X_train_3d.shape}, X_test: {X_test_3d.shape}")
print(f"Classes: {np.unique(y_train)}")

# ---- 4. tsai ResNet ----
from tsai.all import *
from fastai.callback.tracker import SaveModelCallback

# Create datasets
X_combined = np.concatenate([X_train_3d, X_test_3d])
y_combined = np.concatenate([y_train, y_test])

splits = (list(range(len(X_train_3d))),
          list(range(len(X_train_3d), len(X_combined))))

tfms  = [None, [Categorize()]]
dsets = TSDatasets(X_combined, y_combined, tfms=tfms, splits=splits)
dls   = TSDataLoaders.from_dsets(dsets.train, dsets.valid, bs=32, shuffle_train=True)

model = ResNet(dls.vars, dls.c)
learn = Learner(dls, model, loss_func=CrossEntropyLossFlat(), metrics=[accuracy, F1Score(average='macro')],
              cbs=[SaveModelCallback(monitor='f1_score', fname='resnet_best', with_opt=False)])

# ---- 5. Train ----
print("\n--- Training ResNet ---")
learn.fit_one_cycle(150, lr_max=1e-3)

# ---- 6. Evaluate ----
print("\n--- Evaluation ---")
preds, targets = learn.get_preds(dl=dls.valid)
y_pred = preds.argmax(dim=1).numpy()
y_true = targets.numpy()

acc = accuracy_score(y_true, y_pred)
f1  = f1_score(y_true, y_pred, average='macro')
print(f"Accuracy: {acc:.4f}")
print(f"F1-Score: {f1:.4f}")

day_names = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
print("\n" + classification_report(y_true, y_pred, target_names=day_names, digits=4))

# ---- 7. Confusion Matrix ----
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=day_names, yticklabels=day_names)
plt.title(f'ResNet (tsai) - Acc={acc:.4f}, F1={f1:.4f}')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.savefig("../models/resnet_confusion_matrix.png", dpi=150)
plt.show()
print("Saved: models/resnet_confusion_matrix.png")

# ---- 8. Save model ----
import os, torch, shutil

save_dir = "../saved_model"
os.makedirs(save_dir, exist_ok=True)

# Load lai weights tot nhat (da duoc SaveModelCallback luu trong qua trinh train)
learn.load('resnet_best')  # load best weights back
print("\nLoaded best model weights (based on best F1-score during training)")

# Luu best model dang .pt (PyTorch native)
best_pt_path = os.path.join(save_dir, "resnet_best.pt")
torch.save(model.state_dict(), best_pt_path)

# Luu bang tsai export (bao gom ca model + dls, load lai bang load_learner)
learn.export(os.path.join(save_dir, "resnet_tsai.pkl"))

# Luu bang PyTorch state_dict cuoi cung (last epoch)
# (luc nay da load best nen cung la best weights)
torch.save(model.state_dict(), os.path.join(save_dir, "resnet_weights.pth"))

print(f"\nModel saved to {save_dir}/")
print(f"  resnet_best.pt     - best model weights (.pt)")
print(f"  resnet_tsai.pkl    - full learner (load_learner)")
print(f"  resnet_weights.pth - weights only (torch.load)")
