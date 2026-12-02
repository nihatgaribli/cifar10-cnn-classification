# %% [markdown]
# # Şəkillərin təsnifatı üçün CNN modelinin hazırlanması
#
# **Fənn:** Süni intellekt — Sərbəst iş
# **Müəllif:** Nihat Qəribli
# **Baza:** CIFAR-10 (10 sinif, 32×32 rəngli şəkillər)
# **Kitabxana:** PyTorch
#
# Bu notebook tapşırığın 6 mərhələsini ardıcıl yerinə yetirir:
#
# 1. CIFAR-10 bazasının seçilməsi və tədqiqi
# 2. Şəkillərin əvvəlcədən emalı (normallaşdırma, augmentasiya, train/validation bölgüsü)
# 3. CNN arxitekturasının hazırlanması (sadə baza model + əsas VGG tipli model)
# 4. Modelin öyrədilməsi
# 5. Dəqiqliyin qiymətləndirilməsi (test dəqiqliyi, siniflər üzrə metrikalar, qarışıqlıq matrisi)
# 6. Nəticələrin vizuallaşdırılması (öyrənmə əyriləri, filtrlər, xüsusiyyət xəritələri, Grad-CAM, t-SNE)
#
# Notebook həm lokal GPU-da, həm də Google Colab-da əvvəldən sona qədər işləyir.

# %% [markdown]
# ## 0. Mühitin hazırlanması

# %%
import contextlib
import io
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.manifold import TSNE
from sklearn.metrics import classification_report, confusion_matrix

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
# Təkrarlana bilən nəticələr: eyni avadanlıqda hər işə salmada eyni rəqəmlər
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = device.type == "cuda"

DATA_DIR = Path("data")
FIG_DIR = Path("figures")
CKPT_DIR = Path("checkpoints")
for d in (DATA_DIR, FIG_DIR, CKPT_DIR):
    d.mkdir(exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})

print(f"PyTorch {torch.__version__}, cihaz: {device}"
      + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

# %% [markdown]
# ## 1. Şəkil bazasının seçilməsi: CIFAR-10
#
# **Niyə CIFAR-10?**
#
# - Kompüter görməsində ən çox istifadə olunan etalon bazalardan biridir, ona görə nəticəni ədəbiyyatla müqayisə etmək asandır.
# - 60 000 rəngli şəkil, 10 balanslı sinif: hər sinifdə 6 000 şəkil (50 000 öyrətmə + 10 000 test).
# - Şəkillər kiçikdir (32×32×3), buna görə model adi GPU-da bir neçə dəqiqəyə öyrədilir.
# - MNIST-dən xeyli çətindir: obyektlər müxtəlif fon, bucaq və işıqlandırmada çəkilib, bəzi siniflər (pişik/it, avtomobil/yük maşını) bir-birinə çox oxşayır.

# %%
# İlk işə salmada ~170 MB yüklənir; progress bar notebook-u doldurmasın deyə gizlədilir
with contextlib.redirect_stderr(io.StringIO()):
    train_raw = torchvision.datasets.CIFAR10(DATA_DIR, train=True, download=True)
    test_raw = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=True)

CLASSES = train_raw.classes
CLASSES_AZ = ["təyyarə", "avtomobil", "quş", "pişik", "maral",
              "it", "qurbağa", "at", "gəmi", "yük maşını"]

X_train_all = train_raw.data            # (50000, 32, 32, 3), uint8
y_train_all = np.array(train_raw.targets)
X_test = test_raw.data                  # (10000, 32, 32, 3), uint8
y_test = np.array(test_raw.targets)

print("Öyrətmə şəkilləri:", X_train_all.shape, X_train_all.dtype)
print("Test şəkilləri:   ", X_test.shape)
print("Siniflər:", dict(enumerate(CLASSES)))

# %%
fig, axes = plt.subplots(10, 10, figsize=(10, 10.6))
for c in range(10):
    idx = np.random.choice(np.where(y_train_all == c)[0], 10, replace=False)
    for k, i in enumerate(idx):
        ax = axes[c, k]
        ax.imshow(X_train_all[i])
        ax.set_xticks([]); ax.set_yticks([])
        if k == 0:
            ax.set_ylabel(CLASSES[c], rotation=0, ha="right", va="center", fontsize=9)
fig.suptitle("CIFAR-10: hər sinifdən 10 təsadüfi şəkil", y=0.995)
plt.tight_layout()
plt.savefig(FIG_DIR / "01_numune_sekiller.png")
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for ax, y, title in [(axes[0], y_train_all, "Öyrətmə dəsti"), (axes[1], y_test, "Test dəsti")]:
    counts = np.bincount(y, minlength=10)
    ax.bar(CLASSES, counts, color="#4C72B0")
    ax.set_title(f"{title}: siniflərin paylanması")
    ax.set_ylabel("Şəkil sayı")
    ax.tick_params(axis="x", rotation=45)
    for i, v in enumerate(counts):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "02_sinif_paylanmasi.png")
plt.show()

# %% [markdown]
# Siniflər tam balanslıdır, ona görə **dəqiqlik (accuracy)** əsas metrika kimi düzgündür: heç bir sinfin üstünlüyü nəticəni süni şəkildə yüksəltmir.

# %% [markdown]
# ## 2. Şəkillərin əvvəlcədən emalı
#
# Emal addımları:
#
# | Addım | Nə edir | Niyə lazımdır |
# |---|---|---|
# | Train / validation bölgüsü | 50 000 şəkildən 5 000-i (hər sinifdən 500) validation üçün ayrılır | Hiperparametrlər və ən yaxşı epoxa test dəstinə baxmadan seçilsin |
# | [0, 1] miqyaslama | Piksel dəyərləri 255-ə bölünür | Ədədi sabitlik |
# | Normallaşdırma | Hər kanaldan öyrətmə dəstinin ortası çıxılır, standart meyilə bölünür | Qradiyent enişi daha sürətli və sabit yığılır |
# | Augmentasiya (yalnız öyrətmədə) | 4 piksel reflect padding + təsadüfi 32×32 kəsim, 50% ehtimalla üfüqi əksetmə | Modelin görmədiyi variasiyalar yaradır, overfitting-i azaldır |
#
# Bütün baza GPU yaddaşına yüklənir və augmentasiya da GPU-da edilir. Bu, DataLoader işçilərindən asılılığı aradan qaldırır və öyrətməni bir neçə dəfə sürətləndirir.

# %%
# Stratifikasiya olunmuş validation bölgüsü: hər sinifdən 500 şəkil
rng = np.random.default_rng(SEED)
val_idx = np.concatenate([rng.choice(np.where(y_train_all == c)[0], 500, replace=False)
                          for c in range(10)])
train_mask = np.ones(len(y_train_all), dtype=bool)
train_mask[val_idx] = False

X_train, y_train = X_train_all[train_mask], y_train_all[train_mask]
X_val, y_val = X_train_all[val_idx], y_train_all[val_idx]

# Normallaşdırma statistikaları YALNIZ öyrətmə hissəsindən hesablanır (məlumat sızmasının qarşısı)
MEAN = (X_train / 255.0).mean(axis=(0, 1, 2))
STD = (X_train / 255.0).std(axis=(0, 1, 2))
print(f"Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
print("Kanal ortaları:", MEAN.round(4), " standart meyillər:", STD.round(4))

mean_t = torch.tensor(MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
std_t = torch.tensor(STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)


def to_tensor(x_uint8):
    """(N, H, W, C) uint8 -> (N, C, H, W) normallaşdırılmış float32, GPU-da."""
    x = torch.from_numpy(x_uint8).to(device).permute(0, 3, 1, 2).float() / 255.0
    return (x - mean_t) / std_t


def denormalize(x):
    """Normallaşdırılmış tensoru göstərmək üçün [0, 1] aralığına qaytarır."""
    return (x * std_t + mean_t).clamp(0, 1)


Xtr, Xva, Xte = to_tensor(X_train), to_tensor(X_val), to_tensor(X_test)
ytr, yva, yte = (torch.from_numpy(a).long().to(device) for a in (y_train, y_val, y_test))
print("Tensor forması:", tuple(Xtr.shape), Xtr.dtype, Xtr.device)

# %%
def augment(x, pad=4):
    """GPU-da təsadüfi kəsim (reflect padding ilə) və üfüqi əksetmə."""
    n, c, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    i = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    j = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    rows = (i[:, None] + torch.arange(h, device=x.device))[:, None, :, None]
    cols = (j[:, None] + torch.arange(w, device=x.device))[:, None, None, :]
    batch = torch.arange(n, device=x.device)[:, None, None, None]
    chan = torch.arange(c, device=x.device)[None, :, None, None]
    out = xp[batch, chan, rows, cols]
    flip = torch.rand(n, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


# Augmentasiyanın nümunəsi: eyni şəkil 8 dəfə təsadüfi dəyişdirilib
sample = Xtr[:4]
fig, axes = plt.subplots(4, 9, figsize=(11, 5.2))
for r in range(4):
    axes[r, 0].imshow(denormalize(sample[r:r + 1])[0].permute(1, 2, 0).cpu())
    axes[r, 0].set_title("orijinal" if r == 0 else "", fontsize=9)
    for k in range(1, 9):
        aug = augment(sample[r:r + 1])
        axes[r, k].imshow(denormalize(aug)[0].permute(1, 2, 0).cpu())
for ax in axes.flat:
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Augmentasiya: təsadüfi kəsim + üfüqi əksetmə")
plt.tight_layout()
plt.savefig(FIG_DIR / "03_augmentasiya.png")
plt.show()

# %% [markdown]
# ## 3. CNN arxitekturasının hazırlanması
#
# İki model qurulur ki, arxitektura qərarlarının təsiri ölçülə bilsin:
#
# **a) Sadə CNN (baza model).** 2 konvolyusiya qatı + 1 tam əlaqəli gizli qat. Batch normalization, dropout və augmentasiya yoxdur. Bu, "minimal işləyən CNN"-dir və əsas modelin nə qədər irəlilədiyini göstərmək üçün istinad nöqtəsidir.
#
# **b) Əsas model — VGG tipli CNN.** Üç konvolyusiya bloku, hər blokda iki `Conv3×3 → BatchNorm → ReLU` qatı:
#
# ```text
# Giriş 3×32×32
#   Blok 1: [Conv 3×3, 64]  ×2 → MaxPool 2×2 → Dropout 0.1     →  64×16×16
#   Blok 2: [Conv 3×3, 128] ×2 → MaxPool 2×2 → Dropout 0.2     → 128×8×8
#   Blok 3: [Conv 3×3, 256] ×2                                  → 256×8×8
#   Global Average Pooling                                      → 256
#   Dropout 0.3 → Linear 256 → 10
# ```
#
# Qərarların əsaslandırılması:
#
# - **3×3 nüvələr ardıcıllığı:** iki 3×3 qat bir 5×5 qatla eyni qəbul sahəsini daha az parametr və əlavə qeyri-xəttilik ilə əldə edir (VGG ideyası).
# - **Batch Normalization:** hər qatın girişini sabitləşdirir, böyük öyrənmə sürəti ilə öyrətməyə imkan verir.
# - **Kanal sayının ikiqat artması** fəza ölçüsü yarıya düşəndə: hər blokun hesablama həcmi təxminən bərabər qalır.
# - **Global Average Pooling** böyük `Flatten → Linear` qatı əvəzinə: parametr sayını kəskin azaldır və overfitting-i zəiflədir.
# - **Dropout** dərinlik artdıqca güclənir, çünki dərin qatlar daha çox əzbərləməyə meyllidir.
# - Son blokda pooling yoxdur, ona görə son xüsusiyyət xəritəsi 8×8-dir. Bu, Grad-CAM vizuallaşdırmasını daha detallı edir (6-cı bölmə).

# %%
class SimpleCNN(nn.Module):
    """Baza model: 2 konvolyusiya qatı, regulyarizasiyasız."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32×16×16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 64×8×8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def conv_bn_relu(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class VGGNet(nn.Module):
    """Əsas model: 3 bloklu VGG tipli CNN, BatchNorm + Dropout + GAP."""

    def __init__(self, num_classes=10, widths=(64, 128, 256)):
        super().__init__()
        w1, w2, w3 = widths
        self.features = nn.Sequential(
            conv_bn_relu(3, w1), conv_bn_relu(w1, w1), nn.MaxPool2d(2), nn.Dropout(0.1),
            conv_bn_relu(w1, w2), conv_bn_relu(w2, w2), nn.MaxPool2d(2), nn.Dropout(0.2),
            conv_bn_relu(w2, w3), conv_bn_relu(w3, w3),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(w3, num_classes))

    def embed(self, x):
        """Təsnifatçıdan əvvəlki 256 ölçülü xüsusiyyət vektoru (t-SNE üçün)."""
        return self.pool(self.features(x)).flatten(1)

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


for name, m in [("Sadə CNN", SimpleCNN()), ("VGG tipli CNN", VGGNet())]:
    print(f"{name:15s}: {count_params(m):>10,} parametr")

# %%
# Hər qatın çıxış forması (əsas model)
probe = VGGNet().eval()
x = torch.zeros(1, 3, 32, 32)
print(f"{'Qat':40s} {'Çıxış forması':>18s} {'Parametr':>10s}")
for layer in probe.features:
    x = layer(x)
    print(f"{layer.__class__.__name__ if not isinstance(layer, nn.Sequential) else 'Conv3×3-BN-ReLU':40s}"
          f" {str(tuple(x.shape[1:])):>18s} {sum(p.numel() for p in layer.parameters()):>10,}")
x = probe.pool(x)
print(f"{'AdaptiveAvgPool2d':40s} {str(tuple(x.shape[1:])):>18s} {0:>10,}")
x = probe.head(x)
print(f"{'Dropout + Linear':40s} {str(tuple(x.shape[1:])):>18s} {sum(p.numel() for p in probe.head.parameters()):>10,}")
del probe

# %% [markdown]
# ## 4. Modelin öyrədilməsi
#
# **Öyrətmə parametrləri (əsas model):**
#
# | Parametr | Dəyər | Səbəb |
# |---|---|---|
# | Optimallaşdırıcı | SGD, momentum 0.9, Nesterov | CIFAR-da Adam-dan adətən daha yaxşı ümumiləşdirir |
# | Öyrənmə sürəti cədvəli | OneCycle, maksimum 0.1 | Əvvəl "isinmə", sonra kosinus azalma: az epoxada yüksək dəqiqlik |
# | Weight decay | 5·10⁻⁴ | L2 regulyarizasiya |
# | Itki funksiyası | Cross-entropy, label smoothing 0.1 | Modelin həddən artıq əmin olmasının qarşısını alır |
# | Batch ölçüsü | 128 | |
# | Epoxa sayı | 40 | |
# | Mixed precision | bfloat16 (GPU-da) | Sürət, dəqiqliyə təsiri yoxdur |
#
# Hər epoxanın sonunda model validation dəstində yoxlanılır və **ən yüksək validation dəqiqliyinə malik çəki** saxlanılır. Test dəsti yalnız ən sonda, bir dəfə istifadə olunur.

# %%
@torch.no_grad()
def evaluate(model, X, y, batch_size=1000):
    """İtki, dəqiqlik, ehtimallar və proqnozları qaytarır."""
    model.eval()
    losses, probs = [], []
    for k in range(0, len(X), batch_size):
        xb, yb = X[k:k + batch_size], y[k:k + batch_size]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=USE_AMP):
            logits = model(xb)
        losses.append(F.cross_entropy(logits.float(), yb, reduction="sum").item())
        probs.append(logits.float().softmax(1))
    probs = torch.cat(probs)
    preds = probs.argmax(1)
    return {"loss": sum(losses) / len(X), "acc": (preds == y).float().mean().item(),
            "probs": probs, "preds": preds}


def train_model(model, name, epochs, use_augment, optimizer, scheduler=None,
                label_smoothing=0.0, batch_size=128):
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "lr")}
    best_acc, ckpt = 0.0, CKPT_DIR / f"{name}.pt"
    n = len(Xtr)
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        run_loss, run_correct = 0.0, 0
        for k in range(0, n, batch_size):
            idx = perm[k:k + batch_size]
            xb, yb = Xtr[idx], ytr[idx]
            if use_augment:
                xb = augment(xb)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=USE_AMP):
                logits = model(xb)
                loss = criterion(logits.float(), yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            run_loss += loss.item() * len(idx)
            run_correct += (logits.argmax(1) == yb).sum().item()

        val = evaluate(model, Xva, yva)
        history["train_loss"].append(run_loss / n)
        history["train_acc"].append(run_correct / n)
        history["val_loss"].append(val["loss"])
        history["val_acc"].append(val["acc"])
        history["lr"].append(optimizer.param_groups[0]["lr"])
        if val["acc"] > best_acc:
            best_acc = val["acc"]
            torch.save(model.state_dict(), ckpt)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"[{name}] epoxa {epoch:2d}/{epochs}  "
                  f"train itki {history['train_loss'][-1]:.3f}  train dəq. {history['train_acc'][-1]:.4f}  "
                  f"val itki {val['loss']:.3f}  val dəq. {val['acc']:.4f}  ({time.time() - t0:.0f} s)")

    model.load_state_dict(torch.load(ckpt, map_location=device))
    history["train_time_s"] = time.time() - t0
    history["best_val_acc"] = best_acc
    history["best_epoch"] = int(np.argmax(history["val_acc"])) + 1
    print(f"[{name}] ən yaxşı val dəqiqliyi {best_acc:.4f} (epoxa {history['best_epoch']}), "
          f"vaxt {history['train_time_s']:.0f} s")
    return history

# %% [markdown]
# ### 4.1. Baza modelin öyrədilməsi
#
# Adam (lr = 10⁻³), 20 epoxa, augmentasiyasız və regulyarizasiyasız.

# %%
torch.manual_seed(SEED)
simple = SimpleCNN()
hist_simple = train_model(
    simple, "simple_cnn", epochs=20, use_augment=False,
    optimizer=torch.optim.Adam(simple.parameters(), lr=1e-3),
)

# %% [markdown]
# ### 4.2. Əsas modelin öyrədilməsi

# %%
EPOCHS, BATCH = 40, 128
torch.manual_seed(SEED)
model = VGGNet().to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9,
                            nesterov=True, weight_decay=5e-4)
steps_per_epoch = (len(Xtr) + BATCH - 1) // BATCH
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=0.1, epochs=EPOCHS, steps_per_epoch=steps_per_epoch, pct_start=0.15)
hist_vgg = train_model(model, "vgg_cnn", epochs=EPOCHS, use_augment=True,
                       optimizer=optimizer, scheduler=scheduler,
                       label_smoothing=0.1, batch_size=BATCH)

# %% [markdown]
# ## 5. Dəqiqliyin qiymətləndirilməsi
#
# Hər iki model ən yaxşı validation çəkiləri ilə **test dəstində (10 000 şəkil)** qiymətləndirilir. Test dəsti öyrətmə və model seçimi zamanı heç vaxt istifadə olunmayıb.

# %%
res_simple = evaluate(simple, Xte, yte)
res_vgg = evaluate(model, Xte, yte)


def topk_acc(probs, y, k):
    return (probs.topk(k, 1).indices == y[:, None]).any(1).float().mean().item()


rows = []
for name, m, h, r in [("Sadə CNN", simple, hist_simple, res_simple),
                      ("VGG tipli CNN", model, hist_vgg, res_vgg)]:
    rows.append({
        "model": name,
        "parametr": count_params(m),
        "train_dəq": h["train_acc"][h["best_epoch"] - 1],
        "val_dəq": h["best_val_acc"],
        "test_dəq": r["acc"],
        "test_top3": topk_acc(r["probs"], yte, 3),
        "test_itki": r["loss"],
        "vaxt_s": h["train_time_s"],
    })

print(f"{'Model':15s} {'Parametr':>10s} {'Train':>8s} {'Val':>8s} {'Test':>8s} {'Top-3':>8s} {'Vaxt':>7s}")
for r in rows:
    print(f"{r['model']:15s} {r['parametr']:>10,} {r['train_dəq']:>8.2%} {r['val_dəq']:>8.2%} "
          f"{r['test_dəq']:>8.2%} {r['test_top3']:>8.2%} {r['vaxt_s']:>6.0f}s")

# %% [markdown]
# ### 5.1. Siniflər üzrə metrikalar (əsas model)
#
# - **Precision (dəqiqlik):** model "X sinfidir" dediyi şəkillərin neçə faizi həqiqətən X-dir.
# - **Recall (tamlıq):** həqiqi X şəkillərinin neçə faizini model tapıb.
# - **F1:** precision və recall-un harmonik ortası.

# %%
y_true = yte.cpu().numpy()
y_pred = res_vgg["preds"].cpu().numpy()
report = classification_report(y_true, y_pred, target_names=CLASSES, digits=4, output_dict=True)
print(classification_report(y_true, y_pred, target_names=CLASSES, digits=4))

# %%
cm = confusion_matrix(y_true, y_pred)
cm_norm = cm / cm.sum(1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(17, 6.8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES,
            ax=axes[0], cbar=False)
axes[0].set_title("Qarışıqlıq matrisi (şəkil sayı)")
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES,
            ax=axes[1], cbar=False, vmin=0, vmax=1)
axes[1].set_title("Qarışıqlıq matrisi (sətir üzrə normallaşdırılmış = recall)")
for ax in axes:
    ax.set_xlabel("Proqnoz edilən sinif")
    ax.set_ylabel("Həqiqi sinif")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
plt.tight_layout()
plt.savefig(FIG_DIR / "06_qarisiqliq_matrisi.png")
plt.show()

# %%
# Ən çox qarışdırılan sinif cütləri
off = cm.copy()
np.fill_diagonal(off, 0)
pairs = sorted(((off[i, j], CLASSES[i], CLASSES[j]) for i in range(10) for j in range(10) if i != j),
               reverse=True)[:8]
print("Ən çox edilən səhvlər (həqiqi → proqnoz):")
for n_err, a, b in pairs:
    print(f"  {a:>11s} → {b:<11s} {n_err:4d} şəkil")

# %% [markdown]
# ## 6. Nəticələrin vizuallaşdırılması

# %% [markdown]
# ### 6.1. Öyrənmə əyriləri

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
for h, label, color in [(hist_simple, "Sadə CNN", "#DD8452"), (hist_vgg, "VGG tipli CNN", "#4C72B0")]:
    ep = np.arange(1, len(h["val_acc"]) + 1)
    axes[0].plot(ep, h["train_loss"], color=color, ls="--", label=f"{label} — train")
    axes[0].plot(ep, h["val_loss"], color=color, label=f"{label} — validation")
    axes[1].plot(ep, h["train_acc"], color=color, ls="--", label=f"{label} — train")
    axes[1].plot(ep, h["val_acc"], color=color, label=f"{label} — validation")
axes[0].set_title("İtki funksiyası"); axes[0].set_ylabel("Cross-entropy")
axes[1].set_title("Dəqiqlik"); axes[1].set_ylabel("Dəqiqlik")
axes[1].axhline(res_vgg["acc"], color="#4C72B0", lw=0.8, ls=":")
axes[1].text(1, res_vgg["acc"] + 0.005, f"VGG test: {res_vgg['acc']:.2%}", color="#4C72B0", fontsize=8)
axes[2].plot(np.arange(1, EPOCHS + 1), hist_vgg["lr"], color="#4C72B0")
axes[2].set_title("Öyrənmə sürəti (OneCycle, VGG)"); axes[2].set_ylabel("lr")
for ax in axes:
    ax.set_xlabel("Epoxa"); ax.grid(alpha=0.3)
axes[0].legend(fontsize=8); axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "04_oyrenme_eyrileri.png")
plt.show()

gap_simple = hist_simple["train_acc"][-1] - hist_simple["val_acc"][-1]
gap_vgg = hist_vgg["train_acc"][-1] - hist_vgg["val_acc"][-1]
print(f"Son epoxada train−val dəqiqlik fərqi: Sadə CNN {gap_simple:+.2%}, VGG {gap_vgg:+.2%}")
print(f"Sadə CNN-in val itkisi minimumu epoxa {int(np.argmin(hist_simple['val_loss'])) + 1}-də, "
      f"sonra artır (overfitting).")

# %% [markdown]
# **Qeyd.** Yuxarıdakı train dəqiqliyi öyrətmə zamanı, augmentasiya və dropout açıq ikən ölçülür, ona görə əsas model üçün train−val fərqini olduğundan kiçik göstərir. Ədalətli müqayisə üçün hər iki modelin saxlanmış ən yaxşı çəkisi augmentasiyasız train şəkillərində qiymətləndirilir:

# %%
for name, m, h in [("Sadə CNN", simple, hist_simple), ("VGG tipli CNN", model, hist_vgg)]:
    clean = evaluate(m, Xtr, ytr)["acc"]
    print(f"{name:15s} train (augmentasiyasız) {clean:.2%}   val {h['best_val_acc']:.2%}   fərq {clean - h['best_val_acc']:+.2%}")

# %% [markdown]
# ### 6.2. Siniflər üzrə dəqiqlik: baza model və əsas model

# %%
pc_simple = confusion_matrix(y_true, res_simple["preds"].cpu().numpy()).diagonal() / 1000
pc_vgg = cm.diagonal() / 1000
order = np.argsort(pc_vgg)
xs = np.arange(10)
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.bar(xs - 0.2, pc_simple[order], 0.4, label="Sadə CNN", color="#DD8452")
ax.bar(xs + 0.2, pc_vgg[order], 0.4, label="VGG tipli CNN", color="#4C72B0")
for x, v in zip(xs, pc_vgg[order]):
    ax.text(x + 0.2, v + 0.01, f"{v:.0%}", ha="center", fontsize=8)
ax.set_xticks(xs, [CLASSES[i] for i in order], rotation=30)
ax.set_ylim(0, 1.08); ax.set_ylabel("Test dəqiqliyi (recall)")
ax.set_title("Siniflər üzrə test dəqiqliyi (ən çətin sinifdən ən asana)")
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "05_sinifler_uzre_deqiqlik.png")
plt.show()

# %% [markdown]
# ### 6.3. Düzgün və səhv proqnozlar

# %%
probs = res_vgg["probs"].cpu().numpy()
conf = probs.max(1)


def show_grid(indices, title, fname):
    fig, axes = plt.subplots(3, 8, figsize=(14, 6.3))
    imgs = denormalize(Xte[list(indices)]).permute(0, 2, 3, 1).cpu().numpy()
    for ax, i, img in zip(axes.flat, indices, imgs):
        ok = y_pred[i] == y_true[i]
        ax.imshow(img)
        ax.set_title(f"proq: {CLASSES[y_pred[i]]} ({conf[i]:.0%})\nhəqiqi: {CLASSES[y_true[i]]}",
                     fontsize=8, color="green" if ok else "red")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(FIG_DIR / fname)
    plt.show()


rand_idx = np.random.default_rng(1).choice(len(y_true), 24, replace=False)
show_grid(rand_idx, "Təsadüfi test şəkilləri (yaşıl = düzgün, qırmızı = səhv)", "07_tesadufi_proqnozlar.png")

wrong = np.where(y_pred != y_true)[0]
worst = wrong[np.argsort(-conf[wrong])][:24]
show_grid(worst, "Modelin ən əmin olduğu səhvlər", "08_en_emin_sehvler.png")

# %% [markdown]
# ### 6.4. Birinci qatın filtrləri və xüsusiyyət xəritələri
#
# Birinci konvolyusiya qatının 64 filtri (3×3×3) RGB şəkil kimi göstərilir. Bu qat adətən kənarları, rəng keçidlərini və sadə teksturaları aşkarlayır. Daha dərin qatlarda xüsusiyyət xəritələri getdikcə abstraktlaşır.

# %%
w = model.features[0][0].weight.detach().float().cpu()      # (64, 3, 3, 3)
w = (w - w.amin(dim=(1, 2, 3), keepdim=True)) / (w.amax(dim=(1, 2, 3), keepdim=True)
                                                  - w.amin(dim=(1, 2, 3), keepdim=True))
fig, axes = plt.subplots(4, 16, figsize=(12, 3.2))
for ax, f in zip(axes.flat, w):
    ax.imshow(f.permute(1, 2, 0), interpolation="nearest")
    ax.axis("off")
fig.suptitle("Birinci konvolyusiya qatının 64 filtri")
plt.tight_layout()
plt.savefig(FIG_DIR / "09_filtrler.png")
plt.show()

# %%
img_idx = int(np.where((y_true == 7) & (y_pred == 7))[0][0])   # düzgün tanınmış bir "at" şəkli
acts = {}
hooks = [model.features[i].register_forward_hook(lambda m, inp, out, i=i: acts.__setitem__(i, out))
         for i in (1, 5, 9)]
model.eval()
with torch.no_grad():
    model(Xte[img_idx:img_idx + 1])
for h in hooks:
    h.remove()

fig = plt.figure(figsize=(14, 6))
ax0 = fig.add_subplot(3, 9, (1, 19))
ax0.imshow(denormalize(Xte[img_idx:img_idx + 1])[0].permute(1, 2, 0).cpu())
ax0.set_title(f"Giriş: {CLASSES[y_true[img_idx]]}"); ax0.axis("off")
for r, (layer_i, label) in enumerate([(1, "Blok 1 (32×32)"), (5, "Blok 2 (16×16)"), (9, "Blok 3 (8×8)")]):
    a = acts[layer_i][0].float().cpu()
    top = a.mean((1, 2)).argsort(descending=True)[:8]          # ən aktiv 8 kanal
    for k, ch in enumerate(top):
        ax = fig.add_subplot(3, 9, r * 9 + k + 2)
        ax.imshow(a[ch], cmap="viridis")
        ax.axis("off")
        if k == 0:
            ax.set_title(label, fontsize=9, loc="left")
fig.suptitle("Xüsusiyyət xəritələri: hər blokun ən aktiv 8 kanalı")
plt.tight_layout()
plt.savefig(FIG_DIR / "10_xususiyyet_xeriteleri.png")
plt.show()

# %% [markdown]
# ### 6.5. Grad-CAM: model şəklin hansı hissəsinə baxır?
#
# Grad-CAM son konvolyusiya qatının (256×8×8) xüsusiyyət xəritələrini proqnoz edilən sinfin qradiyenti ilə çəkiləndirir. İsti rənglər qərara ən çox təsir edən bölgələri göstərir. Yaxşı öyrədilmiş model fona deyil, obyektin özünə baxmalıdır.

# %%
def grad_cam(model, x):
    model.eval()
    feats = model.features(x)
    feats.retain_grad()
    logits = model.head(model.pool(feats))
    pred = logits.argmax(1)
    model.zero_grad()
    logits.gather(1, pred[:, None]).sum().backward()
    weights = feats.grad.mean((2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam / (cam.amax((2, 3), keepdim=True) + 1e-8)
    return cam[:, 0].detach().cpu().numpy(), pred.cpu().numpy()


# Hər sinifdən düzgün tanınmış bir şəkil
cam_idx = [int(np.where((y_true == c) & (y_pred == c))[0][1]) for c in range(10)]
cams, preds_cam = grad_cam(model, Xte[cam_idx].clone())
imgs = denormalize(Xte[cam_idx]).permute(0, 2, 3, 1).cpu().numpy()

fig, axes = plt.subplots(2, 10, figsize=(16, 3.9))
for k in range(10):
    axes[0, k].imshow(imgs[k]); axes[0, k].set_title(CLASSES[y_true[cam_idx[k]]], fontsize=9)
    axes[1, k].imshow(imgs[k]); axes[1, k].imshow(cams[k], cmap="jet", alpha=0.45)
for ax in axes.flat:
    ax.axis("off")
fig.suptitle("Grad-CAM: yuxarıda orijinal, aşağıda modelin diqqət xəritəsi")
plt.tight_layout()
plt.savefig(FIG_DIR / "11_gradcam.png")
plt.show()

# %% [markdown]
# ### 6.6. t-SNE: öyrənilmiş xüsusiyyət fəzası
#
# 2 000 test şəklinin təsnifatçıdan əvvəlki 256 ölçülü xüsusiyyət vektorları t-SNE ilə 2 ölçüyə endirilir. Siniflər ayrı-ayrı çoxluqlar əmələ gətirirsə, deməli model sinifləri ayıran təmsilçiliklər öyrənib. Qarışdırılan siniflərin çoxluqları bir-birinə yaxın olmalıdır.

# %%
sub = np.random.default_rng(0).choice(len(y_true), 2000, replace=False)
model.eval()
with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=USE_AMP):
    emb = model.embed(Xte[sub]).float().cpu().numpy()
emb2d = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(emb)

fig, ax = plt.subplots(figsize=(9, 7.5))
palette = sns.color_palette("tab10", 10)
for c in range(10):
    m = y_true[sub] == c
    ax.scatter(emb2d[m, 0], emb2d[m, 1], s=7, color=palette[c], label=CLASSES[c], alpha=0.8)
ax.legend(markerscale=3, fontsize=9, loc="best")
ax.set_title("Əsas modelin xüsusiyyət fəzasının t-SNE proyeksiyası (2 000 test şəkli)")
ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
plt.savefig(FIG_DIR / "12_tsne.png")
plt.show()

# %% [markdown]
# ### 6.7. Nəticələrin saxlanması

# %%
results = {
    "models": rows,
    "per_class": {c: {k: report[c][k] for k in ("precision", "recall", "f1-score")} for c in CLASSES},
    "top_confusions": [{"true": a, "pred": b, "count": int(n)} for n, a, b in pairs],
    "history": {"simple_cnn": {k: v for k, v in hist_simple.items()},
                "vgg_cnn": {k: v for k, v in hist_vgg.items()}},
}
Path("results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print("Saxlanıldı: results.json, figures/, checkpoints/")

# %% [markdown]
# ## 7. Nəticələr və müzakirə
#
# **Yekun nəticələr (CIFAR-10 test dəsti, 10 000 şəkil):**
#
# | Model | Parametr | Test dəqiqliyi | Top-3 | Train−val fərqi (augmentasiyasız train) | Öyrətmə vaxtı |
# |---|---:|---:|---:|---:|---:|
# | Sadə CNN | 545 098 | 70.70% | 92.19% | +25.8 pp | 31 s |
# | **VGG tipli CNN** | **1 148 874** | **92.87%** | **99.16%** | **+6.0 pp** | 117 s |
#
# 1. **Baza seçimi.** CIFAR-10 balanslı bazadır: hər sinifdə test üçün 1 000 şəkil var. Buna görə dəqiqlik burada etibarlı metrikadır. Macro və weighted F1-in eyni çıxması (0.9286) da bunu təsdiq edir.
# 2. **Əvvəlcədən emal.** Normallaşdırma statistikaları yalnız öyrətmə hissəsindən hesablanıb və test dəsti model seçimində istifadə olunmayıb. Bu iki addım məlumat sızmasının qarşısını alır. Validation (92.62%) və test (92.87%) dəqiqliyinin bir-birinə çox yaxın olması ölçmənin etibarlı olduğunu göstərir.
# 3. **Arxitektura.** Əsas model parametr sayına görə baza modeldən cəmi 2.1 dəfə böyükdür, amma test dəqiqliyi 22 faiz bəndi yüksəkdir. Fərqi parametr sayı yaratmır, arxitektura qərarları yaradır: dərinlik, BatchNorm, Global Average Pooling və regulyarizasiya.
# 4. **Öyrətmə.** Sadə CNN 20 epoxada öyrətmə dəstini demək olar ki, əzbərləyir (train 97.9%). Onun validation itkisi 6-cı epoxadan sonra artır, bu da klassik overfitting-dir. Əsas modeldə augmentasiya, dropout, weight decay və label smoothing train−val fərqini 25.8-dən 6.0 faiz bəndinə endirir (hər iki model üçün augmentasiyasız train şəkillərində, ən yaxşı çəki ilə; öyrətmə zamanı ölçülən fərq 4.0 pp-dir). OneCycle cədvəli ilə model cəmi 40 epoxada (~2 dəqiqə) 92%-dən yuxarı dəqiqliyə çatır.
# 5. **Qiymətləndirmə.** Ən asan siniflər avtomobil və gəmidir (F1 ≈ 0.96), ən çətini pişikdir (F1 0.86, recall 84.8%). Səhvlərin ən böyük qrupu pişik↔it cütüdür (137 şəkil), ondan sonra avtomobil↔yük maşını (55) gəlir. Hər iki cüt vizual olaraq bir-birinə ən yaxın siniflərdir və 32×32 ölçüdə onları ayıran detallar (qulaq forması, kuzovun arxası) bir neçə pikselə sığır.
# 6. **Vizuallaşdırma.** Grad-CAM xəritələri modelin fona deyil, obyektin özünə baxdığını göstərir. Xüsusiyyət xəritələrində 1-ci blok kənarları və teksturanı tutur, 3-cü blok isə obyektin yerini aktivləşdirir. t-SNE proyeksiyasında 10 sinif ayrı çoxluqlar əmələ gətirir. Pişik və it çoxluqları bir-birinə bitişikdir; nəqliyyat vasitələri (avtomobil, yük maşını, gəmi, təyyarə) bir tərəfdə, heyvanlar isə digər tərəfdə qruplaşır. Deməli model semantik baxımdan mənalı təmsilçiliklər öyrənib.
#
# **Məhdudiyyətlər və təkmilləşdirmə imkanları:**
#
# - Hər model bir dəfə, bir seed ilə öyrədilib. Seed-dən asılı dəyişkənliyi ölçmək üçün bir neçə seed ilə təkrarlamaq lazımdır.
# - Dəqiqliyi daha da artırmaq üçün residual bağlantılar (ResNet-18 CIFAR-10-da adətən ~95% verir), daha uzun öyrətmə, Cutout/MixUp kimi güclü augmentasiya və ya test zamanı augmentasiya (TTA) istifadə oluna bilər.
