"""Optional DeBERTa fine-tuning, adapted from atlas/wikiclass_night.py.

Input rows: (title, lead, binary_label). The caller supplies their own
labeled records, keeping final evaluation separate. Model weights and
source labels are not distributed.
"""
import math


def _text(title, lead):
    return f"{title}. {lead[:600]}"


def train_deberta(rows, output, epochs=4, max_len=160, batch=16, lr=3e-5):
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not rows or {row[2] for row in rows} != {0, 1}:
        raise ValueError("Training requires examples from both classes")
    if epochs < 1 or batch < 1 or max_len < 1:
        raise ValueError("Training parameters must be positive")
    torch.manual_seed(7)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    name = "microsoft/deberta-v3-small"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=2).float().to(dev)
    y = torch.tensor([row[2] for row in rows])
    weights = torch.tensor([1.0, (len(y) - y.sum().item()) / y.sum().item()], device=dev)
    lossf = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(rows) / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, (steps - s) / steps))
    rng = np.random.default_rng(7)
    model.train()
    for ep in range(epochs):
        order = rng.permutation(len(rows))
        total = 0.0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            enc = tok([_text(rows[j][0], rows[j][1]) for j in idx],
                      truncation=True, max_length=max_len, padding="max_length",
                      return_tensors="pt").to(dev)
            loss = lossf(model(**enc).logits, y[idx].to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item()
        print(f"Epoch {ep + 1}/{epochs}: loss {total / math.ceil(len(rows) / batch):.3f}")
    model.save_pretrained(output)
    tok.save_pretrained(output)
    return model, tok
