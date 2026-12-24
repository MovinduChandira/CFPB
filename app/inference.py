"""Inference for the CFPB debt-collection complaint classifier (final Model D).

Pipeline (identical to training): whitespace clean -> mask 4-digit years -> frozen MiniLM
(all-MiniLM-L6-v2, max 256 tokens, L2-normalised) -> standardise with 2024 statistics ->
small MLP head -> temperature scaling (fitted on 2024 validation fold).
"""
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def preprocess(text):
    text = re.sub(r"\s+", " ", text or "").strip()
    return YEAR_RE.sub("YEAR", text)


class Head(nn.Module):
    def __init__(self, d_in, n_classes, hidden=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


class ComplaintClassifier:
    def __init__(self, model_dir):
        self.dir = Path(model_dir)
        self.meta = json.load(open(self.dir / "meta.json"))
        sc = np.load(self.dir / "scaler.npz")
        self.mu, self.sd = sc["mu"], sc["sd"]
        self.classes = self.meta["classes"]
        self.T = float(self.meta["temperature"])
        self.head = Head(len(self.mu), len(self.classes), self.meta.get("hidden", 256))
        self.head.load_state_dict(torch.load(self.dir / "head.pt", map_location="cpu"))
        self.head.eval()
        self._encoder = None

    def _load_encoder(self):
        from sentence_transformers import SentenceTransformer
        enc = SentenceTransformer(self.meta["encoder"], device="cpu")
        enc.max_seq_length = self.meta["max_seq_length"]
        return enc

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = self._load_encoder()
        return self._encoder

    def embed(self, texts):
        clean = [preprocess(t) for t in texts]
        emb = self.encoder.encode(clean, batch_size=32, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(emb, dtype="float32")

    def predict_embeddings(self, emb):
        z = torch.as_tensor((emb - self.mu) / self.sd, dtype=torch.float32)
        with torch.no_grad():
            logits = self.head(z) / self.T
            return torch.softmax(logits, dim=1).numpy()

    def predict(self, texts):
        return self.predict_embeddings(self.embed(texts))

    def is_truncated(self, text):
        clean = preprocess(text)
        tok = getattr(self.encoder, "tokenizer", None)
        if tok is not None:
            return len(tok(clean)["input_ids"]) > self.meta["max_seq_length"]
        return len(clean.split()) > 190        # rough fallback: ~256 word pieces
