# Şəkillərin təsnifatı üçün CNN modelinin hazırlanması

Süni intellekt fənni üzrə sərbəst iş. CIFAR-10 bazasında 10 sinifli şəkil təsnifatı, PyTorch ilə.

**Nəticə:** VGG tipli CNN (1.15M parametr) test dəstində **92.87%** dəqiqlik göstərir (top-3: 99.16%). Sadə baza CNN-in dəqiqliyi 70.70%-dir.

## Fayllar

| Fayl | Məzmun |
|---|---|
| `cnn_cifar10.ipynb` | Əsas iş: icra olunmuş notebook, bütün nəticələr və qrafiklər içindədir |
| `cnn_cifar10.py` | Notebook-un mənbə kodu (`# %%` cell formatında) |
| `figures/` | 12 qrafik (PNG) |
| `results.json` | Bütün metrikalar və öyrənmə tarixçəsi |
| `checkpoints/` | Öyrədilmiş modellərin çəkiləri |
| `prezentasiya.pptx` | 26 slaydlıq təqdimat (qeydlərdə çıxış mətni ilə) |
| `Serbest_is_CNN_CIFAR10.docx` | 20 səhifəlik yazılı hesabat (Word), təqdimatın ardıcıllığı ilə |
| `report/` | Hesabatı yaradan skript (`build_report.py`) və sxem şəkilləri |
| `CNN_izah.html` | CNN-in sıfırdan izahı, kod bələdçisi və müdafiə sualları (brauzerdə açılır, interaktiv) |

CIFAR-10 repoda saxlanılmır: notebook ilk dəfə işə salınanda onu avtomatik olaraq `data/` qovluğuna yükləyir (~170 MB).

## Əsas qrafiklər

![Öyrənmə əyriləri](figures/04_oyrenme_eyrileri.png)

![Qarışıqlıq matrisi](figures/06_qarisiqliq_matrisi.png)

![Grad-CAM](figures/11_gradcam.png)

## Tapşırığın mərhələləri notebook-da

1. Baza seçimi: CIFAR-10, nümunə şəkillər, siniflərin paylanması
2. Əvvəlcədən emal: train/validation bölgüsü, normallaşdırma, GPU-da augmentasiya
3. Arxitektura: sadə CNN (baza) və VGG tipli CNN (əsas model)
4. Öyrətmə: SGD + OneCycle, label smoothing, ən yaxşı validation çəkisinin saxlanması
5. Qiymətləndirmə: test dəqiqliyi, top-3, precision/recall/F1, qarışıqlıq matrisi
6. Vizuallaşdırma: öyrənmə əyriləri, səhv proqnozlar, filtrlər, xüsusiyyət xəritələri, Grad-CAM, t-SNE

## İşə salmaq

```bash
pip install torch torchvision matplotlib seaborn scikit-learn
jupyter notebook cnn_cifar10.ipynb
```

GPU ilə (RTX 5070) bütün notebook təxminən 3 dəqiqəyə işləyir. GPU olmadıqda da işləyir, amma daha yavaş. Nəticələr təkrarlana biləndir: eyni avadanlıqda hər dəfə eyni rəqəmlər alınır.
