import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from models.architectures import SignLSTM, SignGRU, SignTransformer

DATA_DIR = "data/processed"
SAVE_DIR = "ml/models/checkpoints"
BATCH_SIZE = 32
EPOCHS = 80
PATIENCE = 15
LR = 1e-3


class SignDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx].clone()
        if self.augment:
            # Slight random scaling + Gaussian noise on non-zero landmarks
            mask = (x != 0).float()
            scale = torch.empty(1).uniform_(0.92, 1.08).item()
            noise = torch.randn_like(x) * 0.01
            x = (x * scale + noise) * mask
        return x, self.y[idx]


def train_and_evaluate(name, model, train_loader, val_loader, test_loader, device):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0
    patience_counter = 0
    best_path = os.path.join(SAVE_DIR, f"best_{name.lower()}.pt")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Validation
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                preds = model(xb.to(device)).argmax(dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(yb.numpy())
        val_acc = accuracy_score(val_targets, val_preds)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    # Load best checkpoint and evaluate on test set
    model.load_state_dict(torch.load(best_path, weights_only=True))
    model.eval()
    test_preds, test_targets = [], []
    start = time.perf_counter()
    with torch.no_grad():
        for xb, yb in test_loader:
            preds = model(xb.to(device)).argmax(dim=1).cpu().numpy()
            test_preds.extend(preds)
            test_targets.extend(yb.numpy())
    elapsed_ms = ((time.perf_counter() - start) / len(test_targets)) * 1000

    acc = accuracy_score(test_targets, test_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        test_targets, test_preds, average="macro", zero_division=0
    )

    print(
        f"{name:<15} | Val Acc: {best_val_acc*100:5.2f}% | Test Acc: {acc*100:5.2f}% | "
        f"Prec: {prec*100:5.2f}% | Rec: {rec*100:5.2f}% | F1: {f1*100:5.2f}% | "
        f"Inf: {elapsed_ms:.2f} ms/sample"
    )
    return {
        "model": name,
        "val_acc": round(best_val_acc * 100, 2),
        "test_acc": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1_score": round(f1 * 100, 2),
        "inference_ms": round(elapsed_ms, 2),
    }


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}\n")

    X_train, y_train = np.load(f"{DATA_DIR}/X_train.npy"), np.load(f"{DATA_DIR}/y_train.npy")
    X_val, y_val = np.load(f"{DATA_DIR}/X_val.npy"), np.load(f"{DATA_DIR}/y_val.npy")
    X_test, y_test = np.load(f"{DATA_DIR}/X_test.npy"), np.load(f"{DATA_DIR}/y_test.npy")

    num_classes = len(np.unique(y_train))
    input_dim = X_train.shape[2]

    train_loader = DataLoader(SignDataset(X_train, y_train, augment=True), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SignDataset(X_val, y_val), batch_size=BATCH_SIZE)
    test_loader = DataLoader(SignDataset(X_test, y_test), batch_size=BATCH_SIZE)

    models_to_run = [
        ("LSTM", SignLSTM(input_dim=input_dim, num_classes=num_classes)),
        ("GRU", SignGRU(input_dim=input_dim, num_classes=num_classes)),
        ("Transformer", SignTransformer(input_dim=input_dim, num_classes=num_classes)),
    ]

    results = []
    for name, model in models_to_run:
        res = train_and_evaluate(name, model, train_loader, val_loader, test_loader, device)
        results.append(res)

    with open(os.path.join(SAVE_DIR, "comparison_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved checkpoints and comparison_results.json to {SAVE_DIR}/")


if __name__ == "__main__":
    main()