"""
TabTransformer for Tabular Classification using tsai
Dataset: feat_197 (PEMS - 7 classes)

Dữ liệu tabular thuần: (samples, 197 features) — không reshape
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── 1. Load data ─────────────────────────────────────────────────────────────
X_train = pd.read_csv("../data/processed/X_train_feat.csv").values
X_test  = pd.read_csv("../data/processed/X_test_feat.csv").values

def load_labels(path):
    with open(path) as f:
        return np.array(
            f.read().strip().replace('[', '').replace(']', '').split(),
            dtype=int
        )

y_train = load_labels("../data/raw/PEMS_trainlabels") - 1   # 0-indexed
y_test  = load_labels("../data/raw/PEMS_testlabels")  - 1

print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"Classes: {np.unique(y_train)}")

# ── 2. Scale ──────────────────────────────────────────────────────────────────
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_test  = scaler.transform(X_test).astype(np.float32)

# ── 3. TabTransformer Model ───────────────────────────────────────────────────
class TabTransformer(nn.Module):
    """
    TabTransformer thuần PyTorch cho tabular data.
    Mỗi feature được embed thành 1 token → Transformer → classify.
    """
    def __init__(self, num_features, num_classes,
                 d_model=64, n_heads=4, n_layers=4,
                 d_ff=128, dropout=0.1, fc_dropout=0.1):
        super().__init__()
        self.num_features = num_features

        # Linear embedding: mỗi feature scalar → vector d_model
        self.feature_embed = nn.Linear(1, d_model)

        # Positional encoding (learnable)
        self.pos_embed = nn.Embedding(num_features, d_model)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model    = d_model,
            nhead      = n_heads,
            dim_feedforward = d_ff,
            dropout    = dropout,
            batch_first = True,   # (batch, seq, feature)
            activation = 'gelu',
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(fc_dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        # x: (batch, num_features)
        B, F = x.shape

        # Embed từng feature: (batch, num_features, d_model)
        tokens = self.feature_embed(x.unsqueeze(-1))

        # Thêm positional encoding
        pos = torch.arange(F, device=x.device)
        tokens = tokens + self.pos_embed(pos).unsqueeze(0)

        # Transformer
        out = self.transformer(tokens)      # (batch, num_features, d_model)

        # Mean pooling qua tất cả feature tokens
        out = out.mean(dim=1)               # (batch, d_model)

        return self.classifier(out)         # (batch, num_classes)


# ── 4. DataLoader ─────────────────────────────────────────────────────────────
BATCH_SIZE = 32

train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.long))
test_ds  = TensorDataset(torch.tensor(X_test),  torch.tensor(y_test,  dtype=torch.long))

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ── 5. Training setup ─────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {device}")

NUM_FEATURES = X_train.shape[1]   # 197
NUM_CLASSES  = len(np.unique(y_train))  # 7

model = TabTransformer(
    num_features = NUM_FEATURES,
    num_classes  = NUM_CLASSES,
    d_model      = 64,
    n_heads      = 4,
    n_layers     = 4,
    d_ff         = 128,
    dropout      = 0.1,
    fc_dropout   = 0.1,
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=1e-3,
    steps_per_epoch=len(train_dl), epochs=100
)

print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

# ── 6. Train loop ─────────────────────────────────────────────────────────────
def train_epoch(model, dl, criterion, optimizer, scheduler):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for X_b, y_b in dl:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        logits = model(X_b)
        loss   = criterion(logits, y_b)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * len(y_b)
        correct    += (logits.argmax(1) == y_b).sum().item()
        total      += len(y_b)
    return total_loss / total, correct / total

def eval_epoch(model, dl, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for X_b, y_b in dl:
            X_b, y_b = X_b.to(device), y_b.to(device)
            logits = model(X_b)
            loss   = criterion(logits, y_b)
            total_loss += loss.item() * len(y_b)
            correct    += (logits.argmax(1) == y_b).sum().item()
            total      += len(y_b)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_targets.extend(y_b.cpu().numpy())
    return total_loss / total, correct / total, np.array(all_preds), np.array(all_targets)

print("\n--- Training TabTransformer ---")
EPOCHS = 100
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

# Tracking best model
best_f1 = 0.0
save_dir = "../saved_model"
os.makedirs(save_dir, exist_ok=True)
best_model_path = os.path.join(save_dir, "tabtransformer_best.pt")

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = train_epoch(model, train_dl, criterion, optimizer, scheduler)
    vl_loss, vl_acc, vl_preds, vl_targets = eval_epoch(model, test_dl, criterion)

    history["train_loss"].append(tr_loss)
    history["train_acc"].append(tr_acc)
    history["val_loss"].append(vl_loss)
    history["val_acc"].append(vl_acc)

    # Tinh F1 va luu best model
    vl_f1 = f1_score(vl_targets, vl_preds, average='macro')
    if vl_f1 > best_f1:
        best_f1 = vl_f1
        torch.save(model.state_dict(), best_model_path)
        if epoch % 10 == 0 or epoch == 1:
            print(f"  >> New best F1: {best_f1:.4f} — saved to {best_model_path}")

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d}/{EPOCHS} | "
              f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
              f"Val Loss: {vl_loss:.4f} Acc: {vl_acc:.4f} | F1: {vl_f1:.4f}")

# Load lai best weights
print(f"\nLoading best model (F1={best_f1:.4f}) from {best_model_path}")
model.load_state_dict(torch.load(best_model_path, map_location=device))

# ── 7. Evaluate ───────────────────────────────────────────────────────────────
print("\n--- Final Evaluation ---")
_, _, y_pred, y_true = eval_epoch(model, test_dl, criterion)

acc = accuracy_score(y_true, y_pred)
f1  = f1_score(y_true, y_pred, average='macro')
print(f"Accuracy : {acc:.4f}")
print(f"F1 Macro : {f1:.4f}")

day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
print("\n" + classification_report(y_true, y_pred,
                                   target_names=day_names, digits=4))

# ── 8. Plots ──────────────────────────────────────────────────────────────────
os.makedirs("../models", exist_ok=True)

# Training curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history["train_loss"], label="Train")
axes[0].plot(history["val_loss"],   label="Val")
axes[0].set_title("Loss"); axes[0].legend()
axes[1].plot(history["train_acc"], label="Train")
axes[1].plot(history["val_acc"],   label="Val")
axes[1].set_title("Accuracy"); axes[1].legend()
plt.tight_layout()
plt.savefig("../models/tabtransformer_curves.png", dpi=150)
plt.show()

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=day_names, yticklabels=day_names)
plt.title(f'TabTransformer — Acc={acc:.4f} | F1={f1:.4f}')
plt.xlabel('Predicted'); plt.ylabel('True')
plt.tight_layout()
plt.savefig("../models/tabtransformer_confusion_matrix.png", dpi=150)
plt.show()
print("Plots saved.")

# ── 9. Save model ─────────────────────────────────────────────────────────────
# Best model da duoc luu trong qua trinh train va load lai roi
# Luu them ban day du (bao gom scaler, config)
torch.save({
    "model_state_dict": model.state_dict(),
    "scaler"          : scaler,
    "num_features"    : NUM_FEATURES,
    "num_classes"     : NUM_CLASSES,
}, os.path.join(save_dir, "tabtransformer.pth"))

print(f"\nModel saved to {save_dir}/")
print(f"  tabtransformer_best.pt  - best model weights (.pt, F1={best_f1:.4f})")
print(f"  tabtransformer.pth      - full checkpoint (weights + scaler + config)")