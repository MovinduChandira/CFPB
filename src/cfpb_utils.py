"""Shared helpers for notebooks 03-06 (CFPB noise- and drift-robust classifier)."""
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

TEXT_COL = "text_nodate"
LABEL = "issue"
ID = "complaint_id"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------ metrics
def expected_calibration_error(probs, y_true, n_bins=15):
    """Standard ECE: weighted gap between confidence and accuracy over equal-width confidence bins."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_bins(probs, y_true, n_bins=15):
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append((conf[m].mean(), correct[m].mean(), int(m.sum())))
    return rows  # (mean confidence, accuracy, count)


def evaluate(probs, y_true, n_classes):
    pred = probs.argmax(axis=1)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro"),
        "per_class_f1": f1_score(y_true, pred, average=None, labels=list(range(n_classes))),
        "ece": expected_calibration_error(probs, y_true),
    }


# ------------------------------------------------------------------ embeddings
def encode_texts(texts, model_name="sentence-transformers/all-MiniLM-L6-v2", max_len=256, batch_size=128):
    from sentence_transformers import SentenceTransformer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("encoding on", dev, "(on CPU this is slow; use a Colab GPU runtime)")
    model = SentenceTransformer(model_name, device=dev)
    model.max_seq_length = max_len
    emb = model.encode(list(texts), batch_size=batch_size, show_progress_bar=True,
                       convert_to_numpy=True, normalize_embeddings=True)
    return emb.astype("float32")


def cached_embeddings(path, texts, **kw):
    path = Path(path)
    if path.exists():
        emb = np.load(path)
        assert len(emb) == len(texts), f"{path.name}: cached rows {len(emb)} != {len(texts)}; delete the cache"
        return emb
    emb = encode_texts(texts, **kw)
    np.save(path, emb)
    return emb


# ------------------------------------------------------------------ classification head
class Head(nn.Module):
    def __init__(self, d_in, n_classes, hidden=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


def predict_proba(model, X, batch=2048, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=device)
            out.append(F.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


def train_head(Xtr, ytr, n_classes, Xva=None, yva=None, sample_weight=None, label_smoothing=0.0,
               epochs=40, patience=5, fixed_epochs=None, lr=1e-3, weight_decay=1e-4,
               hidden=256, dropout=0.2, batch=256, seed=42, device=None):
    """Train a small MLP head on frozen embeddings.

    Loss per example = CE (optionally label-smoothed) multiplied by sample_weight, averaged over the batch
    (same form as L_CW = -(1/N) sum_i w_i log P(y_i|x_i) when sample_weight is given).
    If Xva is given, early stopping uses validation macro-F1; pass fixed_epochs to retrain without validation.
    Returns (model, best_epoch).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    model = Head(Xtr.shape[1], n_classes, hidden, dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    X = torch.as_tensor(np.array(Xtr), dtype=torch.float32)
    y = torch.as_tensor(np.array(ytr), dtype=torch.long)
    w = torch.ones(len(y)) if sample_weight is None else torch.as_tensor(sample_weight, dtype=torch.float32)
    n_epochs = fixed_epochs or epochs
    gen = torch.Generator().manual_seed(seed)

    best_f1, best_epoch, best_state, bad = -1.0, n_epochs, None, 0
    for ep in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(len(y), generator=gen)
        for i in range(0, len(y), batch):
            idx = perm[i:i + batch]
            xb, yb, wb = X[idx].to(device), y[idx].to(device), w[idx].to(device)
            loss = (F.cross_entropy(model(xb), yb, reduction="none", label_smoothing=label_smoothing) * wb).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if Xva is not None and fixed_epochs is None:
            f1 = f1_score(yva, predict_proba(model, Xva, device=device).argmax(1), average="macro")
            if f1 > best_f1:
                best_f1, best_epoch, bad = f1, ep, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


# ------------------------------------------------------------------ temporal regularisation (domain-adversarial)
class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grad_reverse(x, lam):
    return _GradReverse.apply(x, lam)


class DANNNet(nn.Module):
    """Same issue network as Head (Linear-ReLU-Dropout-Linear), plus a year classifier behind a gradient-reversal layer."""

    def __init__(self, d_in, n_classes, hidden=256, dropout=0.2, dom_hidden=64):
        super().__init__()
        self.feat = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.cls = nn.Linear(hidden, n_classes)
        self.dom = nn.Sequential(nn.Linear(hidden, dom_hidden), nn.ReLU(), nn.Linear(dom_hidden, 2))

    def forward(self, x):                      # issue logits (so predict_proba works unchanged)
        return self.cls(self.feat(x))

    def domain_logits(self, h, lam):
        return self.dom(grad_reverse(h, lam))


def train_dann(Xs, ys, Xt, n_classes, lam=0.1, sample_weight=None, epochs=7, lr=1e-3, weight_decay=1e-4,
               hidden=256, dropout=0.2, batch=256, seed=42, device=None):
    """Unsupervised temporal domain adaptation.

    Xs, ys: labelled source period (2024). Xt: unlabelled target period (2025 adaptation pool, labels never used).
    Loss = weighted issue CE on the source batch + domain CE (2024 vs 2025) whose gradient is reversed (scaled by
    lam_p) before it reaches the shared layer. lam_p ramps from 0 to lam over training (standard DANN schedule).
    Returns the trained model.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    model = DANNNet(Xs.shape[1], n_classes, hidden, dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    Xs_t = torch.as_tensor(np.array(Xs), dtype=torch.float32)
    ys_t = torch.as_tensor(np.array(ys), dtype=torch.long)
    Xt_t = torch.as_tensor(np.array(Xt), dtype=torch.float32)
    w = torch.ones(len(ys_t)) if sample_weight is None else torch.as_tensor(np.array(sample_weight), dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)

    steps_per_epoch = math.ceil(len(ys_t) / batch)
    total, step = epochs * steps_per_epoch, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(ys_t), generator=gen)
        for i in range(0, len(ys_t), batch):
            idx = perm[i:i + batch]
            tid = torch.randint(0, len(Xt_t), (len(idx),), generator=gen)
            xs, yb, wb = Xs_t[idx].to(device), ys_t[idx].to(device), w[idx].to(device)
            xt = Xt_t[tid].to(device)

            lam_p = lam * (2.0 / (1.0 + math.exp(-10.0 * step / total)) - 1.0)
            hs, ht = model.feat(xs), model.feat(xt)
            loss_issue = (F.cross_entropy(model.cls(hs), yb, reduction="none") * wb).mean()
            dom_y = torch.cat([torch.zeros(len(idx)), torch.ones(len(idx))]).long().to(device)
            loss_dom = F.cross_entropy(model.domain_logits(torch.cat([hs, ht]), lam_p), dom_y)

            opt.zero_grad()
            (loss_issue + loss_dom).backward()
            opt.step()
            step += 1
    return model


def hidden_features(model, X, batch=4096, device=None):
    """Shared representation (256-d) used by the issue classifier; works for Head and DANNNet."""
    device = device or next(model.parameters()).device
    model.eval()
    net = model.feat if hasattr(model, "feat") else model.net[:3]
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.as_tensor(np.array(X[i:i + batch]), dtype=torch.float32, device=device)
            out.append(net(xb).cpu().numpy())
    return np.concatenate(out)


def year_probe_auc(H_train, d_train, H_test, d_test):
    """Train a fresh linear probe to tell 2024 from 2025 on a representation; AUC near 0.5 = year-invariant."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(H_train)
    clf = LogisticRegression(max_iter=500).fit(sc.transform(H_train), d_train)
    return float(roc_auc_score(d_test, clf.predict_proba(sc.transform(H_test))[:, 1]))
