"""Starter code: DNA methylation prediction (CBS MiniHack).
Load data -> split by sequence -> mean baseline -> masked dilated CNN -> predictions.csv
Only uses the provided files. Trained from scratch.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import zipfile

DATA = "."          # folder containing the 5 provided files
L = 10000
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
np.random.seed(0)

# ---------------------------------------------------------------- loading
LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate(b"ACGT"):
    LUT[c] = i                      # A=0 C=1 G=2 T=3


def load_seqs(path):
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    return np.stack([LUT[np.frombuffer(l.encode(), dtype=np.uint8)] for l in lines])


def load_idx(path):
    return np.loadtxt(path, dtype=np.int64)     # (N, 2): sequence, position of the C


Xtr = load_seqs(f"{DATA}/train_sequences.txt")             # (15000, 10000)
Xte = load_seqs(f"{DATA}/test_sequences.txt")              # (5000, 10000)
itr = load_idx(f"{DATA}/train_CpG_index.txt")
ite = load_idx(f"{DATA}/test_CpG_index.txt")
vtr = np.loadtxt(f"{DATA}/train_methylation_values.txt", dtype=np.float32)

# sanity checks: position is a C and the next base is a G
assert (Xtr[itr[:, 0], itr[:, 1]] == 1).all() and (Xtr[itr[:, 0], itr[:, 1] + 1] == 2).all()
assert (Xte[ite[:, 0], ite[:, 1]] == 1).all() and (Xte[ite[:, 0], ite[:, 1] + 1] == 2).all()
assert len(vtr) == len(itr)

# label array: NaN where there is no label, value/100 (0-1 scale) at CpGs
Ytr = np.full(Xtr.shape, np.nan, dtype=np.float32)
Ytr[itr[:, 0], itr[:, 1]] = vtr / 100.0

# ---------------------------------------------------------------- split BY SEQUENCE
perm = np.random.permutation(len(Xtr))
n_val = int(0.15 * len(Xtr))
val_ids, tr_ids = perm[:n_val], perm[n_val:]

# ---------------------------------------------------------------- baseline
mean_val = np.nanmean(Ytr[tr_ids])
yv = Ytr[val_ids]
base_mse = np.nanmean((yv - mean_val) ** 2) * 100 ** 2
print(f"Global-mean baseline val MSE: {base_mse:.2f}")


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.bn = nn.BatchNorm1d(c)
        self.conv = nn.Conv1d(c, c, 3, padding=d, dilation=d)

    def forward(self, x):
        return x + self.conv(F.gelu(self.bn(x)))


class Net(nn.Module):
    def __init__(self, c=64, dilations=(1, 2, 4, 8, 16, 32, 64, 128, 256)):
        super().__init__()
        self.stem = nn.Conv1d(4, c, 15, padding=7)
        self.blocks = nn.Sequential(*[Block(c, d) for d in dilations])
        self.head = nn.Conv1d(c, 1, 1)

    def forward(self, x):                      # x: (B, L) ints 0-3
        h = F.one_hot(x.long().clamp(max=3), 4).permute(0, 2, 1).float()
        h = self.blocks(self.stem(h))
        return torch.sigmoid(self.head(h)).squeeze(1)    # (B, L) in 0-1


def masked_sse(pred, y):
    m = ~torch.isnan(y)
    return ((pred[m] - y[m]) ** 2).sum(), m.sum()


@torch.no_grad()
def evaluate(model, X, Y, bs=64):
    model.eval()
    sse, n = 0.0, 0
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).to(dev)
        y = torch.from_numpy(Y[i:i + bs]).to(dev)
        s, c = masked_sse(model(x), y)
        sse += s.item(); n += c.item()
    return sse / n * 100 ** 2                  # MSE in original 0-100 units


# ---------------------------------------------------------------- training
model = Net().to(dev)
EPOCHS, BS, CROP = 15, 32, 5000
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
steps = EPOCHS * (len(tr_ids) // BS)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
best, best_state = 1e9, None

for ep in range(EPOCHS):
    model.train()
    np.random.shuffle(tr_ids)
    for i in range(0, len(tr_ids) - BS + 1, BS):
        ids = tr_ids[i:i + BS]
        s = np.random.randint(0, L - CROP + 1)          # random crop
        x = torch.from_numpy(Xtr[ids, s:s + CROP]).to(dev)
        y = torch.from_numpy(Ytr[ids, s:s + CROP]).to(dev)
        sse, n = masked_sse(model(x), y)
        loss = sse / n.clamp(min=1)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    v = evaluate(model, Xtr[val_ids], Ytr[val_ids])
    print(f"epoch {ep:2d}  val MSE {v:.2f}")
    if v < best:
        best = v
        best_state = {k: t.clone() for k, t in model.state_dict().items()}

model.load_state_dict(best_state)
print(f"best val MSE {best:.2f}  (baseline {base_mse:.2f})")

# ---------------------------------------------------------------- predict test
model.eval()
out = np.zeros(Xte.shape, dtype=np.float32)
with torch.no_grad():
    for i in range(0, len(Xte), 64):
        x = torch.from_numpy(Xte[i:i + 64]).to(dev)
        out[i:i + 64] = model(x).cpu().numpy()

preds = np.clip(out[ite[:, 0], ite[:, 1]] * 100.0, 0, 100)   # same order as test_CpG_index.txt
assert len(preds) == 461553 and not np.isnan(preds).any()
np.savetxt("predictions.csv", preds, fmt="%.4f")             # no header, one value per line
with zipfile.ZipFile("submission.zip", "w") as z:
    z.write("predictions.csv")
print("wrote submission.zip")