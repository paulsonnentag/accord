"""Train the press -> text network for one layout.

Usage:
  python scripts/train.py --layout layouts/accord7.json --data W/corpus \
      --minutes 120 --out models/accord7.pt

Training text is turned into presses on the fly with the layout, so any
layout can be trained from the same corpus. The learning rate follows a
cosine schedule over the given wall-clock budget.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from accord.layout import mapping_groups  # noqa: E402
from accord.model import PAD, SPACE, Encoder, PressModel, loss_fn, pad_batch, save_model  # noqa: E402

MIX = {"web": 0.38, "reddit": 0.25, "subs": 0.15, "email": 0.08, "blog": 0.14}


def load_lines(path, limit=None):
    out = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                out.append(line)
                if limit and len(out) >= limit:
                    break
    return out


class Stream:
    """Packs consecutive segments of one source into sequences of presses."""

    def __init__(self, data_dir, encoder, split="train", seed=0, limit=None):
        self.enc = encoder
        self.rng = random.Random(seed)
        self.src = {s: load_lines(os.path.join(data_dir, f"{s}.{split}.txt"), limit) for s in MIX}
        self.names = list(MIX)
        self.weights = [MIX[s] for s in self.names]

    def sample(self, max_len):
        src = self.rng.choices(self.names, self.weights)[0]
        lines = self.src[src]
        i = self.rng.randrange(len(lines))
        target = self.rng.randint(max_len // 4, max_len)
        ids, le, up, af = [], [], [], []
        while i < len(lines):
            e = self.enc.encode(lines[i])
            if ids and len(ids) + 1 + len(e[0]) > target:
                break
            if ids:
                ids.append(SPACE); le.append(-100); up.append(-100); af.append(-100)
            for a, b in zip((ids, le, up, af), e):
                a.extend(b)
            i += 1
        ids, le, up, af = ids[:max_len], le[:max_len], up[:max_len], af[:max_len]
        if self.rng.random() < 0.3 and len(ids) > 2:
            # cut off mid-text: the model must also work while typing
            cut = self.rng.randrange(1, len(ids))
            ids, le, up, af = ids[:cut], le[:cut], up[:cut], af[:cut]
        return ids, le, up, af

    def batch(self, tokens, max_len):
        seqs, n = [], 0
        while n < tokens:
            s = self.sample(max_len)
            if s[0]:
                seqs.append(s)
                n += len(s[0])
        return [pad_batch([s[k] for s in seqs], PAD if k == 0 else -100) for k in range(4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch-tokens", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    lay = json.load(open(a.layout))
    groups = mapping_groups(lay["presses"])
    enc = Encoder(groups)
    model = PressModel(d=a.d, layers=a.layers, heads=a.heads, ff=a.ff, max_len=max(384, a.max_len))
    model.set_layout(enc)
    print(f"layout {lay['name']}: {groups}  params {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    train = Stream(a.data, enc, "train", a.seed)
    dev = Stream(a.data, enc, "dev", 1234, limit=20000)
    dev_batches = [dev.batch(a.batch_tokens, a.max_len) for _ in range(4)]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
    budget = a.minutes * 60
    t0 = time.time()
    step, warm = 0, 300
    log = []
    while True:
        el = time.time() - t0
        if el > budget:
            break
        frac = el / budget
        lr = a.lr * min(1.0, (step + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        b = train.batch(a.batch_tokens, a.max_len)
        loss, parts = loss_fn(model, *b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 200 == 0:
            model.eval()
            with torch.no_grad():
                dl = [loss_fn(model, *db)[1] for db in dev_batches]
                acc = []
                for db in dev_batches:
                    lg = model(db[0])[0].argmax(-1)
                    m = db[1] != -100
                    acc.append(((lg == db[1]) & m).sum().item() / m.sum().item())
            dlet = sum(d[0] for d in dl) / len(dl)
            row = dict(step=step, minutes=round(el / 60, 1), lr=lr, train_letter=parts[0],
                       dev_letter=dlet, dev_letter_acc=sum(acc) / len(acc))
            log.append(row)
            print(json.dumps(row), flush=True)
            save_model(a.out, model, groups, {"layout": lay, "log": log})
    save_model(a.out, model, groups, {"layout": lay, "log": log, "steps": step})
    print("done", step, flush=True)


if __name__ == "__main__":
    main()
