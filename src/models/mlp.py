"""Residual Tabular MLP for multi-class and binary IDS, compatible with Captum IG."""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models_saved" / "mlp.pt"


class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.block(x))


class ResidualIDSMLP(nn.Module):
    """Differentiable residual MLP outputting multi-class logits."""

    def __init__(self, input_dim, hidden_dim=192, n_blocks=2, n_classes=7, dropout=0.15):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)]
        )
        self.head = nn.Linear(hidden_dim, n_classes)
        self.config = {
            "input_dim": int(input_dim),
            "hidden_dim": int(hidden_dim),
            "n_blocks": int(n_blocks),
            "n_classes": int(n_classes),
            "dropout": float(dropout),
        }

    def forward(self, x):
        h = self.stem(x)
        h = self.blocks(h)
        return self.head(h)

    @torch.no_grad()
    def predict_proba(self, x):
        """Return numpy array of shape (N, n_classes)."""
        self.eval()
        t = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        return torch.softmax(self(t), dim=1).cpu().numpy()

    @torch.no_grad()
    def predict_attack_proba(self, x):
        """Return P(Attack) = 1 - P(BENIGN) assuming class 0 is BENIGN."""
        p = self.predict_proba(x)
        return 1.0 - p[:, 0]


def train_mlp(
    X_train,
    y_train,
    X_val,
    y_val,
    hidden_dim=192,
    n_blocks=2,
    epochs=45,
    batch_size=256,
    lr=2e-3,
    seed=42,
):
    """Train ResidualIDSMLP with AdamW, cosine schedule, and validation early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_tr = torch.as_tensor(X_train, dtype=torch.float32)
    y_tr = torch.as_tensor(y_train, dtype=torch.long)
    X_va = torch.as_tensor(X_val, dtype=torch.float32)

    n_classes = int(max(y_train.max(), y_val.max())) + 1
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    # Mild inverse-sqrt weighting balances rare attacks without distorting probabilities
    weights = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    weights = weights / weights.mean()
    class_weights = torch.as_tensor(weights, dtype=torch.float32)

    model = ResidualIDSMLP(
        input_dim=X_tr.shape[1],
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        n_classes=n_classes,
        dropout=0.15,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.02)

    best_score = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr))
        total_loss = 0.0
        for idx in perm.split(batch_size):
            if len(idx) < 2:
                continue  # BatchNorm1d requires batch size >= 2 during training
            opt.zero_grad()
            logits = model(X_tr[idx])
            loss = loss_fn(logits, y_tr[idx])
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_preds = model(X_va).argmax(dim=1).numpy()
        val_acc = accuracy_score(y_val, val_preds)
        val_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)
        score = 0.5 * val_acc + 0.5 * val_f1
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            print(
                f"  MLP epoch {ep + 1:2d}/{epochs} | loss {total_loss / len(X_tr):.4f} "
                f"| val_acc {val_acc:.4f} | val_macro_f1 {val_f1:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def save_model(model, path=MODEL_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict()}, path)


def load_model(path=MODEL_PATH):
    """Load the trained ResidualIDSMLP in eval mode."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = ResidualIDSMLP(**cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
