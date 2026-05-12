import os
import sys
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

# Đường dẫn base để đảm bảo lưu đúng thư mục (cho dù run ở đâu)
BASE_DIR = r"C:\Users\admin\Desktop\time series"
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Đưa folder models vào sys.path để import được tabtransformer
if MODELS_DIR not in sys.path:
    sys.path.append(MODELS_DIR)

# ── 1. Load data ─────────────────────────────────────────────────────────────
X_train = pd.read_csv(os.path.join(BASE_DIR, "data/processed/X_train_feat.csv")).values
X_test  = pd.read_csv(os.path.join(BASE_DIR, "data/processed/X_test_feat.csv")).values

def load_labels(path):
    with open(path) as f:
        return np.array(
            f.read().strip().replace('[', '').replace(']', '').split(),
            dtype=int
        )

y_train = load_labels(os.path.join(BASE_DIR, "data/raw/PEMS_trainlabels")) - 1
y_test  = load_labels(os.path.join(BASE_DIR, "data/raw/PEMS_testlabels")) - 1

print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"Classes: {np.unique(y_train)}")

# ── 2. Scale (ngăn ngừa Data Leakage) ─────────────────────────────────────────
# Chỉ fit trên tập train, sau đó transform trên cả train và test
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_test  = scaler.transform(X_test).astype(np.float32)

# ── 3. MLP Model ──────────────────────────────────────────────────────────────
class MLP(nn.Module):
    """
    Mạng MLP tiêu chuẩn với Batch Normalization và Dropout
    để ngăn ngừa Overfitting.
    """
    def __init__(self, num_features, num_classes, hidden_dims=[512, 256, 128], dropout=0.4):
        super().__init__()
        
        layers = []
        in_dim = num_features
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim)) # Ngăn overfit & tăng tốc hội tụ
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))   # Ngăn overfit
            in_dim = h_dim
            
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.net(x)

# ── 4. DataLoader ─────────────────────────────────────────────────────────────
BATCH_SIZE = 32

train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.long))
test_ds  = TensorDataset(torch.tensor(X_test),  torch.tensor(y_test,  dtype=torch.long))

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ── 5. Training setup ─────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
print(f"\nUsing device: {device}")

NUM_FEATURES = X_train.shape[1]   # 197
NUM_CLASSES  = len(np.unique(y_train))  # 7

model = MLP(
    num_features=NUM_FEATURES,
    num_classes=NUM_CLASSES,
    hidden_dims=[512, 256, 128],
    dropout=0.4
).to(device)

criterion = nn.CrossEntropyLoss()
# Dùng Weight Decay (L2 penalty) để giảm overfit
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
# Learning rate scheduler
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

# ── 6. Train loop ─────────────────────────────────────────────────────────────
def train_epoch(model, dl, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for X_b, y_b in dl:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        logits = model(X_b)
        loss   = criterion(logits, y_b)
        loss.backward()
        optimizer.step()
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

print("\n--- Training MLP ---")
EPOCHS = 100
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

best_f1 = 0.0
save_dir = os.path.join(BASE_DIR, "saved_model")
os.makedirs(save_dir, exist_ok=True)
best_model_path = os.path.join(save_dir, "mlp_best.pt")

# Early Stopping
patience = 15
patience_counter = 0

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = train_epoch(model, train_dl, criterion, optimizer)
    vl_loss, vl_acc, vl_preds, vl_targets = eval_epoch(model, test_dl, criterion)
    history["train_loss"].append(tr_loss)
    history["train_acc"].append(tr_acc)
    history["val_loss"].append(vl_loss)
    history["val_acc"].append(vl_acc)
    vl_f1 = f1_score(vl_targets, vl_preds, average='macro')
    scheduler.step(vl_f1)
    
    if vl_f1 > best_f1:
        best_f1 = vl_f1
        torch.save(model.state_dict(), best_model_path)
        patience_counter = 0
        if epoch % 10 == 0 or epoch == 1:
            print(f"  >> New best F1: {best_f1:.4f} — saved to {best_model_path}")
    else:
        patience_counter += 1

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d}/{EPOCHS} | "
              f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
              f"Val Loss: {vl_loss:.4f} Acc: {vl_acc:.4f} | F1: {vl_f1:.4f}")
              
    if patience_counter >= patience:
        print(f"Early stopping triggered at epoch {epoch}")
        break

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
os.makedirs(MODELS_DIR, exist_ok=True)

# Training curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history["train_loss"], label="Train")
axes[0].plot(history["val_loss"],   label="Val")
axes[0].set_title("MLP Loss"); axes[0].legend()
axes[1].plot(history["train_acc"], label="Train")
axes[1].plot(history["val_acc"],   label="Val")
axes[1].set_title("MLP Accuracy"); axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(MODELS_DIR, "mlp_curves.png"), dpi=150)
plt.close()

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=day_names, yticklabels=day_names)
plt.title(f'MLP — Acc={acc:.4f} | F1={f1:.4f}')
plt.xlabel('Predicted'); plt.ylabel('True')
plt.tight_layout()
plt.savefig(os.path.join(MODELS_DIR, "mlp_confusion_matrix.png"), dpi=150)
plt.close()
print("MLP plots saved.")

# Save full model
torch.save({
    "model_state_dict": model.state_dict(),
    "scaler"          : scaler,
    "num_features"    : NUM_FEATURES,
    "num_classes"     : NUM_CLASSES,
}, os.path.join(save_dir, "mlp.pth"))
print(f"\nModel saved to {save_dir}/")

# ── 9. Compare with TabTransformer ────────────────────────────────────────────
print("\n--- Comparing with TabTransformer ---")
try:
    # ── Inline definition of TabTransformer for evaluation ──
    class TabTransformer(nn.Module):
        def __init__(self, num_features, num_classes,
                     d_model=64, n_heads=4, n_layers=4,
                     d_ff=128, dropout=0.1, fc_dropout=0.1):
            super().__init__()
            self.num_features = num_features
            self.feature_embed = nn.Linear(1, d_model)
            self.pos_embed = nn.Embedding(num_features, d_model)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model    = d_model,
                nhead      = n_heads,
                dim_feedforward = d_ff,
                dropout    = dropout,
                batch_first = True,
                activation = 'gelu',
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            self.classifier = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Dropout(fc_dropout),
                nn.Linear(d_model, num_classes),
            )

        def forward(self, x):
            B, F = x.shape
            tokens = self.feature_embed(x.unsqueeze(-1))
            pos = torch.arange(F, device=x.device)
            tokens = tokens + self.pos_embed(pos).unsqueeze(0)
            out = self.transformer(tokens)
            out = out.mean(dim=1)
            return self.classifier(out)
    
    tab_model = TabTransformer(
        num_features = NUM_FEATURES,
        num_classes  = NUM_CLASSES,
        d_model      = 64,
        n_heads      = 4,
        n_layers     = 4,
        d_ff         = 128,
        dropout      = 0.1,
        fc_dropout   = 0.1,
    ).to(device)

    tab_best_path = os.path.join(save_dir, "tabtransformer.pth")
    if os.path.exists(tab_best_path):
        print(f"Loading TabTransformer from {tab_best_path}")
        checkpoint = torch.load(tab_best_path, map_location=device, weights_only=False)
        if "model_state_dict" in checkpoint:
            tab_model.load_state_dict(checkpoint["model_state_dict"])
        else:
            tab_model.load_state_dict(checkpoint)
        _, _, tab_pred, tab_true = eval_epoch(tab_model, test_dl, criterion)
        tab_acc = accuracy_score(tab_true, tab_pred)
        tab_f1  = f1_score(tab_true, tab_pred, average='macro')
        print(f"TabTransformer - Accuracy: {tab_acc:.4f}, F1: {tab_f1:.4f}")
        
        # Bar plot comparison
        metrics = ['Accuracy', 'F1 Macro']
        mlp_scores = [acc, f1]
        tab_scores = [tab_acc, tab_f1]

        x = np.arange(len(metrics))
        width = 0.35

        fig, ax = plt.subplots(figsize=(8, 6))
        rects1 = ax.bar(x - width/2, mlp_scores, width, label='MLP', color='skyblue')
        rects2 = ax.bar(x + width/2, tab_scores, width, label='TabTransformer', color='coral')

        ax.set_ylabel('Scores')
        ax.set_title('Performance Comparison: MLP vs TabTransformer')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylim([0, 1.1])
        ax.legend(loc='lower right')

        ax.bar_label(rects1, padding=3, fmt='%.4f')
        ax.bar_label(rects2, padding=3, fmt='%.4f')

        plt.tight_layout()
        comparison_path = os.path.join(MODELS_DIR, "model_comparison.png")
        plt.savefig(comparison_path, dpi=150)
        plt.close()
        print(f"Comparison plot saved to {comparison_path}.")
    else:
        print("TabTransformer best model not found. Cannot evaluate and compare.")
except ImportError:
    print("Could not import TabTransformer. Comparison skipped.")
except Exception as e:
    print(f"Error during comparison: {e}")