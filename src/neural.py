"""Neural-network challenger for cancellation risk: the MLP, its parameter count and the training loop."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class CancelMLP(nn.Module):
    """in -> Linear 64 -> BatchNorm -> ReLU -> Linear 32 -> BatchNorm -> ReLU -> Linear 1 (logit)."""

    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                 nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
                                 nn.Linear(32, 1))
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def count_params(n_in: int) -> int:
    """By formula: linear weights + biases, plus batch-norm scale (gamma) and shift (beta)."""
    linear = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
    return linear + 2 * 64 + 2 * 32


@torch.no_grad()
def logits(model: CancelMLP, X: torch.Tensor) -> torch.Tensor:
    model.eval()                               # batch norm uses its running statistics
    return model(X)


def train_mlp(model: CancelMLP, X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, seed: int,
              lr: float = 1e-3, patience: int = 8, max_epochs: int = 60) -> tuple[dict, list[dict]]:
    """Adam + weighted BCE-with-logits, ReduceLROnPlateau and early stopping on validation PR-AUC.
    Returns the best state_dict and one row per epoch."""
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=256, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y_tr == 0).sum() / (y_tr == 1).sum(), dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    X_val_t = torch.from_numpy(X_val)
    best, best_state, wait, history = -1.0, None, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()                    # 1 zero the gradients
            out = model(xb)                    # 2 forward pass
            loss = loss_fn(out, yb)            # 3 loss
            loss.backward()                    # 4 backward pass
            opt.step()                         # 5 optimiser step
            total += loss.item() * len(xb)
        val_pr = average_precision_score(y_val, logits(model, X_val_t).numpy())
        lr_used = opt.param_groups[0]["lr"]
        sched.step(val_pr)
        improved = val_pr > best
        if improved:
            best, wait = val_pr, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        history.append({"epoch": epoch, "train_loss": total / len(X_tr), "val_pr_auc": val_pr, "lr": lr_used, "best": "*" if improved else ""})
        if wait >= patience:
            break
    return best_state, history
