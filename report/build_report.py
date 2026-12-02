"""Build the written report (Word) for the CNN / CIFAR-10 coursework.

The structure follows the presentation slide by slide. Numbers are read from
results.json; figures come from ../figures and ./fig (diagrams cropped from slides).
Usage: python build_report.py [toc.json]
"""
import json
import os
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = json.load(open(os.path.join(ROOT, 'results.json'), encoding='utf-8'))
TOC = json.load(open(sys.argv[1], encoding='utf-8')) if len(sys.argv) > 1 else {}
OUT = os.path.join(ROOT, 'Serbest_is_CNN_CIFAR10.docx')

SIMPLE, VGG = R['models']
PC = R['per_class']
EN = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
AZ = ['təyyarə', 'avtomobil', 'quş', 'pişik', 'maral', 'it', 'qurbağa', 'at', 'gəmi', 'yük maşını']


def az(v, d=2):
    return f'{v:.{d}f}'.replace('.', ',')


def pc(v, d=2):
    return az(v * 100, d)


def num(n):
    return f'{n:,}'.replace(',', ' ')


doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin, sec.right_margin, sec.top_margin, sec.bottom_margin = Cm(3), Cm(1.5), Cm(2), Cm(2)
sec.different_first_page_header_footer = True

st = doc.styles['Normal']
st.font.name = 'Times New Roman'; st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
st.paragraph_format.line_spacing = 1.15
st.paragraph_format.space_after = Pt(4)
for name, size, before, after in [('Heading 1', 14, 0, 10), ('Heading 2', 12, 10, 5)]:
    h = doc.styles[name]
    h.font.name = 'Times New Roman'; h.font.size = Pt(size); h.font.bold = True
    h.font.color.rgb = RGBColor(0, 0, 0); h.font.italic = False
    rpr = h.element.get_or_add_rPr()
    rf = rpr.find(qn('w:rFonts'))
    if rf is None:
        rf = OxmlElement('w:rFonts'); rpr.append(rf)
    for a in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
        rf.set(qn(a), 'Times New Roman')
    for a in ('w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme'):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    h.paragraph_format.space_before = Pt(before); h.paragraph_format.space_after = Pt(after)
    h.paragraph_format.keep_with_next = True

FIG_NO, TAB_NO, HEADINGS = [0], [0], []


def runs(p, text, size=None, italic=False):
    for i, part in enumerate(re.split(r'\*\*', text)):
        if part:
            r = p.add_run(part); r.bold = i % 2 == 1; r.italic = italic
            if size:
                r.font.size = Pt(size)
    return p


def P(text, keep=False, indent=True):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent:
        p.paragraph_format.first_line_indent = Cm(1)
    p.paragraph_format.keep_with_next = keep
    return runs(p, text)


def F(text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text); r.font.name = 'Cambria Math'
    return p


def L(items, numbered=False):
    for i, t in enumerate(items, 1):
        if numbered:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(1.27); p.paragraph_format.first_line_indent = Cm(-0.63)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(1.27))
            p.add_run(f'{i}.\t')
        else:
            p = doc.add_paragraph(style='List Bullet')
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(3)
        runs(p, t)


def H1(text, new_page=True):
    p = doc.add_heading(text, level=1); p.paragraph_format.page_break_before = new_page
    HEADINGS.append((1, text))


def H2(text):
    doc.add_heading(text, level=2); HEADINGS.append((2, text))


def fig(path, caption, width=15.5):
    FIG_NO[0] += 1
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(path, width=Cm(width))
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.paragraph_format.space_after = Pt(10)
    r = c.add_run(f'Şəkil {FIG_NO[0]}. '); r.bold = True; r.font.size = Pt(11)
    r = c.add_run(caption); r.italic = True; r.font.size = Pt(11)
    return FIG_NO[0]


def F_(name):
    return os.path.join(ROOT, 'figures', name)


def S_(k):
    return os.path.join(HERE, 'fig', f'slide_{k:02d}.png')


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement('w:shd'); sh.set(qn('w:val'), 'clear'); sh.set(qn('w:color'), 'auto'); sh.set(qn('w:fill'), color)
    tcPr.append(sh)


def table(caption, rows, widths, size=10.5, hl=()):
    TAB_NO[0] += 1
    c = doc.add_paragraph(); c.paragraph_format.keep_with_next = True
    c.paragraph_format.space_before = Pt(8); c.paragraph_format.space_after = Pt(3)
    r = c.add_run(f'Cədvəl {TAB_NO[0]}. '); r.bold = True; r.font.size = Pt(11)
    r = c.add_run(caption); r.italic = True; r.font.size = Pt(11)
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for i, row in enumerate(rows):
        trPr = t.rows[i]._tr.get_or_add_trPr(); trPr.append(OxmlElement('w:cantSplit'))
        if i == 0:
            trPr.append(OxmlElement('w:tblHeader'))
        for j, v in enumerate(row):
            cell = t.rows[i].cells[j]; cell.width = Cm(widths[j])
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1); p.paragraph_format.line_spacing = 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            if i < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
            runs(p, str(v), size)
            if i == 0:
                for rr in p.runs:
                    rr.bold = True
                shade(cell, 'D9E2F3')
            elif i in hl:
                shade(cell, 'FFF2CC')
    for j, w in enumerate(widths):
        t.columns[j].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return TAB_NO[0]


def code(lines):
    t = doc.add_table(rows=1, cols=1); t.style = 'Table Grid'; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = t.rows[0].cells[0]; cell.width = Cm(16.3); shade(cell, 'F3F4F6')
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
    p = cell.paragraphs[0]
    for k, line in enumerate(lines):
        if k:
            p.add_run().add_break()
        r = p.add_run(line); r.font.name = 'Consolas'; r.font.size = Pt(9)
    p.paragraph_format.line_spacing = 1.0; p.paragraph_format.space_after = Pt(0)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def page_number(section):
    p = section.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    for tag, txt in [('begin', None), (None, 'PAGE'), ('end', None)]:
        if tag:
            e = OxmlElement('w:fldChar'); e.set(qn('w:fldCharType'), tag); r._r.append(e)
        else:
            e = OxmlElement('w:instrText'); e.set(qn('xml:space'), 'preserve'); e.text = txt; r._r.append(e)


page_number(sec)


# ====================================================================== title page
def T(text, size=13, align=WD_ALIGN_PARAGRAPH.CENTER, after=0, before=0):
    p = doc.add_paragraph(); p.alignment = align
    p.paragraph_format.space_after = Pt(after); p.paragraph_format.space_before = Pt(before)
    return runs(p, text, size)


T('**AZƏRBAYCAN RESPUBLİKASI ELM VƏ TƏHSİL NAZİRLİYİ**', 13)
T('**AZƏRBAYCAN TEXNİKİ UNİVERSİTETİ**', 14, after=26)
T('Fakültə: **Yüksək Təhsil İnstitutu**')
T('Kafedra: **Kompüter texnologiyaları**')
T('İxtisas: **Biliklərin əldə edilməsi sistemləri**', after=90)
T('**SƏRBƏST İŞ**', 22, after=14)
T('Fənn: Süni intellekt və maşın öyrənməsi tətbiqləri', 14, after=20)
T('**Mövzu: Şəkillərin təsnifatı üçün CNN modelinin hazırlanması**', 15, after=4)
T('(CIFAR-10 bazası, PyTorch, VGG tipli konvolyusiya şəbəkəsi)', after=110)
for line in ['Magistrant: **Nihat Garibli**', 'Qrup: **M656A4 (I kurs)**', 'Müəllim: **Cəfərov Zəfər**']:
    T(line, align=WD_ALIGN_PARAGRAPH.RIGHT, after=4)
T('**Bakı – 2026**', before=90)

toc_head = doc.add_paragraph(); toc_head.paragraph_format.page_break_before = True
toc_head.alignment = WD_ALIGN_PARAGRAPH.CENTER; toc_head.paragraph_format.space_after = Pt(14)
r = toc_head.add_run('MÜNDƏRİCAT'); r.bold = True; r.font.size = Pt(14)

# ====================================================================== introduction
gain = (VGG['test_dəq'] - SIMPLE['test_dəq']) * 100
H1('Giriş')
P('Şəkillərin avtomatik təsnifatı kompüter görməsinin əsas məsələlərindən biridir: tibbi görüntülərin təhlili, avtonom nəqliyyat, istehsalatda keyfiyyət nəzarəti və axtarış sistemləri bu məsələnin həllinə əsaslanır. Son on ildə bu sahədə ən uğurlu yanaşma **konvolyusiya neyron şəbəkələri** (Convolutional Neural Network, CNN) olub. CNN şəkildən xüsusiyyətləri əl ilə yazılmış qaydalarla deyil, nümunələrdən öyrənərək çıxarır, yəni biliyi verilənlərdən avtomatik əldə edir.')
P('**İşin məqsədi** CIFAR-10 bazasında 10 sinifli şəkil təsnifatı üçün CNN modelini sıfırdan hazırlamaq, onu sadə baza modellə müqayisə etmək və modelin qərarlarını vizuallaşdırma metodları ilə izah etməkdir. Bunun üçün aşağıdakı vəzifələr yerinə yetirilib:', keep=True)
L(['CNN-in nəzəri əsaslarını (konvolyusiya, qatlar, öyrənmə prosesi) izah etmək;',
   'CIFAR-10 bazasını hazırlamaq: bölgü, normallaşdırma və augmentasiya;',
   'sadə baza CNN və VGG tipli əsas model qurmaq, arxitektura qərarlarını əsaslandırmaq;',
   'modelləri öyrətmək və ayrıca test dəstində qiymətləndirmək;',
   'səhvləri, xüsusiyyət xəritələrini, Grad-CAM və t-SNE vizuallaşdırmalarını təhlil etmək.'], numbered=True)
P(f'Əsas nəticə: VGG tipli model öyrətmə zamanı heç vaxt görmədiyi 10 000 test şəklində **{pc(VGG["test_dəq"])}%** dəqiqlik göstərir, yəni 10 şəkildən 9-dan çoxunu düzgün tanıyır. Top-3 dəqiqlik {pc(VGG["test_top3"])}%-dir: demək olar ki, hər şəkildə düzgün sinif modelin ilk üç təxmini arasındadır. Sadə baza CNN-in dəqiqliyi {pc(SIMPLE["test_dəq"])}%-dir, fərq {az(gain, 1)} faiz bəndidir. Əsas model cəmi {num(VGG["parametr"])} parametrlidir, yəni baza modeldən yalnız {az(VGG["parametr"] / SIMPLE["parametr"], 1)} dəfə böyükdür, və 40 epoxa RTX 5070 Laptop GPU-da təxminən {VGG["vaxt_s"]:.0f} saniyəyə öyrədilir.')
P('Bütün kod Python dilində, PyTorch kitabxanası ilə yazılıb və “cnn_cifar10.ipynb” notebook-unda yerləşir. Sabit təsadüfi ədədlər toxumu (seed = 42) və deterministik cuDNN rejimi sayəsində nəticələr eyni avadanlıqda tam təkrarlanır. İşin quruluşu təqdimatın ardıcıllığını izləyir: nəzəri əsas, baza, emal, arxitektura, öyrətmə, qiymətləndirmə, vizuallaşdırma və nəticələr.')

# ====================================================================== 1 theory
H1('1. Nəzəri əsas')
H2('1.1. Şəkil kompüter üçün ədədlər matrisidir')
P('Modelin şəkli necə “gördüyünü” anlamaq üçün əvvəlcə şəklin kompüterdə necə saxlandığına baxaq. Rəqəmsal şəkil piksellərdən ibarət cədvəldir. CIFAR-10 şəkli 32 sətir və 32 sütundan, yəni 1 024 pikseldən ibarətdir. Hər piksel üç ədədlə verilir: qırmızı (R), yaşıl (G) və göy (B) kanalların parlaqlığı. Hər kanal 0 (qaranlıq) ilə 255 (maksimal parlaqlıq) arasında tam ədəddir.')
f1 = fig(S_(3), 'Şəklin ədədlər matrisinə çevrilməsi: 32×32 piksel, üç rəng kanalı və qırmızı kanalın 6×6 hissəsi', 16)
P(f'Şəkil {f1}-də bazadan götürülmüş at şəkli göstərilib. Qırmızı çərçivədəki 6×6 hissənin qırmızı kanalı real ədədlərlə verilib: qaranlıq fon 8–45, atın ağ bədəni isə 240–254 arası qiymətlər alır. Çərçivəli pikselin üç kanaldakı qiyməti [191, 192, 187]-dir, yəni demək olar ağ rəngdir. Beləliklə bir şəkil **3×32×32 = 3 072** ədəddən ibarət tenzora çevrilir. CNN yalnız bu ədədləri görür: “at”, “qulaq”, “quyruq” kimi anlayışlar modelə verilmir, onları model ədədlər arasındakı qanunauyğunluqlardan öyrənməlidir.')

H2('1.2. Konvolyusiya əməliyyatı')
P('CNN-in əsas əməliyyatı konvolyusiyadır. Kiçik çəkilər matrisi – **filtr** (nüvə) – şəklin üzərində sürüşür; hər mövqedə pəncərədəki piksellər filtrin çəkilərinə element-element vurulub toplanır və çıxışda bir ədəd alınır:', keep=True)
F('y[i, j] = Σₘ Σₙ x[i + m, j + n] · w[m, n] + b')
f2 = fig(S_(4), 'Konvolyusiya: 3×3 filtr 6×6 giriş üzərində sürüşür və 4×4 çıxış xəritəsi yaradır', 11.5)
P(f'Şəkil {f2}-dəki filtrin sütunları (−1, 0, 1)-dir, ona görə o, şaquli kənar detektoru kimi işləyir: soldan sağa parlaqlıq dəyişən yerlərdə çıxışda böyük mütləq qiymət alınır, bircins sahələrdə isə sıfıra yaxın. Qırmızı çərçivədəki 3×3 pəncərə filtrə vurulub toplandıqda çıxışda −2 alınır. Konvolyusiyanı tam əlaqəli qatdan fərqləndirən üç xüsusiyyət var:', keep=True)
L(['**Lokal əlaqə.** Hər çıxış neyronu girişin yalnız kiçik sahəsinə (qəbul sahəsinə, burada 3×3) baxır və kənar, künc kimi lokal naxışları tutur.',
   '**Çəkilərin paylaşılması.** Eyni filtr şəklin bütün mövqelərində işləyir. 3 kanaldan 64 kanala 3×3 konvolyusiya cəmi 3·3·3·64 = 1 728 çəki tələb edir; müqayisə üçün 3 072 ölçülü girişi cəmi 128 neyrona bağlayan tam əlaqəli qatda 393 216 çəki olardı.',
   '**Çıxış ölçüsü** O = (W − K + 2P) / S + 1 düsturu ilə hesablanır. W = 32, K = 3, P = 1 (padding), S = 1 (addım) olduqda O = 32, yəni ölçü saxlanılır.'])

H2('1.3. CNN qatları və öyrənmə prosesi')
P('Tipik CNN bir neçə qat növündən qurulur (Şəkil 3). **Konvolyusiya** qatı K filtrlə K xüsusiyyət xəritəsi çıxarır. **ReLU** aktivləşmə funksiyası f(x) = max(0, x) mənfi qiymətləri sıfırlayır və şəbəkəyə qeyri-xəttilik verir; sigmoid funksiyasından fərqli olaraq müsbət bölgədə qradiyenti sönmür. **Max pooling** 2×2 pəncərədə ən böyük qiyməti saxlayaraq ölçünü yarıya endirir və modeli kiçik sürüşmələrə qarşı dözümlü edir. Sonda xəritələr vektora çevrilir – bizim modeldə bunu **Global Average Pooling** (GAP) edir – və tam əlaqəli qat 10 sinif üçün xallar (logitlər) hesablayır. **Softmax** funksiyası xalları ehtimallara çevirir:', keep=True)
F('pₖ = e^zₖ / Σⱼ e^zⱼ')
fig(S_(5), 'CNN qatlarının ardıcıllığı: şəkildən sinif ehtimallarına', 16)
P('Öyrənmə zamanı proqnoz ehtimalları ilə düzgün cavab arasındakı fərq **cross-entropy** itki funksiyası ilə ölçülür: L = −Σ yₖ log pₖ. **Geri yayılma** (backpropagation) alqoritmi itkinin hər çəkiyə görə qradiyentini hesablayır, çəkilər isə qradiyent enmə ilə yenilənir: w ← w − η · ∂L/∂w, burada η öyrənmə sürətidir. Deməli, filtrlər əl ilə yazılmır, verilənlərdən öyrənilir.')
P('Dərin şəbəkələrdə xüsusiyyətlər iyerarxik yaranır: birinci qatlar kənarları və rəng keçidlərini, orta qatlar tekstura və sadə formaları, dərin qatlar obyekt hissələrini (göz, təkər), son qatlar isə bütöv obyekti tanıyır. Bu, 7-ci bölmədə öz modelimizin xüsusiyyət xəritələrində görünəcək. Tarixən bu yanaşma LeNet-5 (1998, əlyazma rəqəmləri) [5], AlexNet (2012, ImageNet, GPU və ReLU) [4], VGG (2014, yalnız 3×3 filtrlər) [9] və BatchNorm ilə ResNet (2015) mərhələlərindən keçib. Bu işdəki əsas model VGG ideyasına əsaslanır.')

# ====================================================================== 2 dataset
H1('2. Verilənlər bazası: CIFAR-10')
P('CIFAR-10 [3] kompüter görməsində ən çox istifadə olunan etalon bazalardan biridir. O, 10 sinifə aid 60 000 rəngli şəkildən ibarətdir: təyyarə, avtomobil, quş, pişik, maral, it, qurbağa, at, gəmi və yük maşını. Hər sinifdə 6 000 şəkil var, standart bölgüdə 50 000 şəkil öyrətmə, 10 000 şəkil test üçündür. Şəkillərin ölçüsü cəmi 32×32 pikseldir.')
fig(F_('01_numune_sekiller.png'), 'CIFAR-10 siniflərindən nümunə şəkillər (orijinal 32×32 ölçüdə)', 14)
table('CIFAR-10 bazasının əsas göstəriciləri',
      [['Göstərici', 'Qiymət'], ['Şəkillərin sayı', '60 000'], ['Ölçü', '32 × 32 piksel, 3 kanal (RGB)'], ['Siniflər', '10, hər birində 6 000 şəkil'],
       ['Standart bölgü', '50 000 öyrətmə / 10 000 test'], ['Bir şəklin ədəd sayı', '3 072']], [6, 9])
P('Bu bazanın seçilməsinin üç səbəbi var. Birincisi, o, etalon bazadır: nəticə ədəbiyyatdakı modellərlə birbaşa müqayisə oluna bilər. İkincisi, kiçik ölçü modeli adi noutbuk GPU-sunda bir neçə dəqiqəyə öyrətməyə imkan verir. Üçüncüsü, tapşırıq sadə görünsə də, əlyazma rəqəmləri bazası MNIST-dən xeyli çətindir: obyektlər müxtəlif fon, bucaq və işıqlandırmada çəkilib, pişik və it, avtomobil və yük maşını kimi siniflər bir-birinə çox oxşayır. 32×32 ölçüdə bu sinifləri ayıran detallar cəmi bir neçə pikseldir.')
fig(F_('02_sinif_paylanmasi.png'), 'Öyrətmə və test dəstlərində siniflərin paylanması', 13)
P('Siniflər tam balanslıdır (Şəkil 5), ona görə dəqiqlik (accuracy) bu məsələ üçün etibarlı metrikadır: model hər hansı sinfə üstünlük verməklə yüksək dəqiqlik əldə edə bilməz.')

# ====================================================================== 3 preprocessing
H1('3. Verilənlərin əvvəlcədən emalı')
H2('3.1. Bölgü və normallaşdırma')
P('50 000 öyrətmə şəklindən 5 000-i **validation** dəsti kimi ayrılıb: hər sinifdən düz 500 şəkil (stratifikasiyalı bölgü, seed = 42). Nəticədə 45 000 şəkil öyrətmə, 5 000 şəkil model seçimi, 10 000 şəkil isə yekun qiymətləndirmə üçün istifadə olunur. Test dəsti yalnız ən sonda, bir dəfə qiymətləndirilir.')
f6 = fig(S_(7), 'Verilənlərin bölgüsü və bir pikselin normallaşdırma zənciri (R kanalı)', 16)
P(f'Piksel qiymətləri iki addımda normallaşdırılır (Şəkil {f6}). Əvvəlcə 255-ə bölünərək [0, 1] aralığına salınır, sonra hər kanaldan orta qiymət çıxılır və standart meyilə bölünür: x′ = (x − μ) / σ. Kanallar üzrə μ = (0,491; 0,482; 0,447), σ = (0,247; 0,244; 0,262). Məsələn, 1-ci bölmədəki çərçivəli pikselin qırmızı kanalı 191 → 191/255 = 0,749 → (0,749 − 0,491)/0,247 = **1,04** qiymətinə çevrilir və modelə məhz bu ədəd verilir. Normallaşdırma bütün girişləri eyni miqyasa gətirir və qradiyent enməni sabitləşdirir.')
P('Vacib metodoloji qayda: μ və σ **yalnız 45 000 öyrətmə şəklindən** hesablanır, ən yaxşı epoxa isə validation dəqiqliyinə görə seçilir. Test dəsti nə normallaşdırma parametrlərinə, nə də model seçiminə təsir edir, ona görə test nəticəsi şişirdilmiş deyil.')

H2('3.2. Augmentasiya')
P('Augmentasiya modelə hər epoxada eyni şəklin bir qədər fərqli variantını göstərir. Bu, verilənlər dəstini süni şəkildə genişləndirir və modelin şəkilləri əzbərləməsinin (overfitting) qarşısını alır. İşdə iki standart çevrilmə istifadə olunub:', keep=True)
L(['şəkil 4 piksel “reflect padding” ilə 40×40 ölçüyə böyüdülür və ondan təsadüfi 32×32 hissə kəsilir: 9 × 9 = 81 mümkün sürüşmə;',
   '50% ehtimalla üfüqi əksetmə edilir.'])
fig(F_('03_augmentasiya.png'), 'Augmentasiya: eyni öyrətmə şəklinin təsadüfi variantları', 15)
P('Augmentasiya yalnız öyrətmə zamanı tətbiq olunur, validation və test şəkilləri dəyişmir. Bütün öyrətmə dəsti GPU yaddaşında saxlanılır (təxminən 553 MB) və augmentasiya bütün batch üçün bir dəfəyə, indeksləmə ilə edilir:', keep=True)
code(['xp = F.pad(x, (4, 4, 4, 4), mode="reflect")   # 40×40',
      'i = torch.randint(0, 9, (n,)); j = torch.randint(0, 9, (n,))',
      'out = xp[batch, chan, rows, cols]               # təsadüfi 32×32 kəsim',
      'flip = torch.rand(n) < 0.5',
      'out = torch.where(flip, out.flip(3), out)      # üfüqi əksetmə'])
P('Bu yanaşma standart DataLoader-ə ehtiyacı aradan qaldırır və bir epoxa təxminən 3 saniyə çəkir.')

# ====================================================================== 4 architecture
H1('4. Modelin arxitekturası')
H2('4.1. Əsas model: üç bloklu VGG tipli CNN')
P('Əsas model VGG [9] ideyasına əsaslanır: yalnız 3×3 filtrlər və bloklar şəklində təşkil olunmuş dərin şəbəkə. Model üç blokdan ibarətdir, hər blokda iki ardıcıl [Conv 3×3, padding 1 → BatchNorm → ReLU] əməliyyatı var (Şəkil 8). Fəza ölçüsü 32-dən 16-ya, sonra 8-ə enir, kanalların sayı isə 64-dən 128-ə və 256-ya qalxır.')
fig(S_(9), 'Əsas modelin arxitekturası: üç blok, GAP və 10 sinifli çıxış', 16)
table('Əsas modelin qatları və tenzor ölçüləri',
      [['Mərhələ', 'Əməliyyat', 'Çıxış ölçüsü'],
       ['Giriş', 'normallaşdırılmış RGB şəkil', '3 × 32 × 32'],
       ['Blok 1', '2 × (Conv 3×3 → BN → ReLU), MaxPool 2×2, Dropout 0,1', '64 × 16 × 16'],
       ['Blok 2', '2 × (Conv 3×3 → BN → ReLU), MaxPool 2×2, Dropout 0,2', '128 × 8 × 8'],
       ['Blok 3', '2 × (Conv 3×3 → BN → ReLU), pooling yoxdur', '256 × 8 × 8'],
       ['GAP', 'hər kanal üzrə orta qiymət', '256'],
       ['Çıxış', 'Dropout 0,3 → Linear', '10']], [2.6, 9.4, 3.6])
P(f'Üçüncü blokdan sonra pooling tətbiq olunmur, ona görə son xüsusiyyət xəritəsi 8×8 qalır və Grad-CAM izahları daha detallı alınır. Global Average Pooling hər kanalı bir ədədə endirir, 256 ölçülü vektor isə tək Linear qatla 10 sinfə çevrilir. Modelin parametrlərinin ümumi sayı **{num(VGG["parametr"])}**-dir.')

H2('4.2. Dizayn qərarları')
P('Arxitekturanın hər elementinin konkret səbəbi var (Cədvəl 3).')
table('Əsas arxitektura qərarları və onların səbəbləri',
      [['Qərar', 'Göstərici', 'Səbəb'],
       ['İki ardıcıl 3×3 qat', '18C² < 25C², −28%', 'bir 5×5 qatla eyni qəbul sahəsi, daha az parametr və əlavə ReLU'],
       ['Batch Normalization', 'maks. lr = 0,1', 'qat girişlərini sabitləşdirir, böyük öyrənmə sürətinə imkan verir; konvolyusiyada bias söndürülüb'],
       ['Kanallar 2× artır', '≈ 37,7 mln MAC', 'fəza ölçüsü yarıya düşəndə hər blokun hesablama həcmi bərabər qalır'],
       ['Global Average Pooling', '2 570 parametr', 'böyük Flatten → Linear qatını əvəz edir, overfitting-i zəiflədir'],
       ['Artan Dropout', '0,1 → 0,2 → 0,3', 'dərin qatlar əzbərləməyə daha meyllidir'],
       ['Son blokda pooling yoxdur', '8×8 xəritə', 'Grad-CAM xəritəsi daha detallı olur']], [4.2, 3.4, 8.0], size=10)

H2('4.3. Parametrlərin paylanması və baza modellə müqayisə')
P('Əsas modelin irəliləyişini ölçmək üçün **sadə baza CNN** qurulub: iki konvolyusiya qatı (32 və 64 kanal), Flatten, 128 neyronlu gizli tam əlaqəli qat və 10 sinifli çıxış. Baza modeldə normallaşdırma, regulyarizasiya və augmentasiya yoxdur. Şəkil 9 hər iki modelin parametrlərinin harada yerləşdiyini eyni miqyasda göstərir.')
fig(S_(11), 'Parametrlərin qatlar üzrə paylanması (zolaqlar eyni miqyasdadır)', 16)
P(f'Sadə CNN-in {num(SIMPLE["parametr"])} parametrinin 524 416-sı, yəni təxminən 96%-i, 64×8×8 = 4 096 ölçülü vektoru 128 neyrona bağlayan bir tam əlaqəli qatdadır. Belə qat öyrətmə şəkillərini əzbərləmək üçün ideal yerdir. VGG modelində isə parametrlərin 99,8%-i xüsusiyyət çıxaran konvolyusiyalardadır, ən çoxu (77,1%) 256 kanallı üçüncü blokdadır, təsnifatçının özü isə GAP sayəsində cəmi 2 570 parametrlidir. Yəni əsas model öz həcmini xüsusiyyət çıxarmağa sərf edir.')
table('Baza və əsas modelin müqayisəsi',
      [['Xüsusiyyət', 'Sadə CNN (baza)', 'VGG tipli CNN (əsas)'],
       ['Konvolyusiya qatları', '2 (32, 64 kanal)', '6 (64 → 128 → 256 kanal)'], ['Normallaşdırma', 'yoxdur', 'BatchNorm hər konvolyusiyadan sonra'],
       ['Təsnifatçı', 'Flatten → FC 128 → 10', 'GAP → Dropout → FC 10'], ['Regulyarizasiya', 'yoxdur', 'Dropout, weight decay, label smoothing'],
       ['Augmentasiya', 'yoxdur', 'təsadüfi kəsim + əksetmə'], ['Optimallaşdırıcı', 'Adam, lr = 10⁻³ sabit', 'SGD + Nesterov, OneCycle'],
       ['Epoxa', '20', '40'], ['Parametr', num(SIMPLE['parametr']), f'{num(VGG["parametr"])} ({az(VGG["parametr"] / SIMPLE["parametr"], 1)}×)']],
      [4.2, 5.2, 6.2], size=10)

# ====================================================================== 5 training
H1('5. Modelin öyrədilməsi')
H2('5.1. Öyrətmə konfiqurasiyası')
table('Əsas modelin öyrətmə parametrləri',
      [['Parametr', 'Dəyər', 'Səbəb'],
       ['Optimallaşdırıcı', 'SGD, momentum 0,9, Nesterov', 'CIFAR-da adətən Adam-dan yaxşı ümumiləşdirir'],
       ['Öyrənmə sürəti', 'OneCycle, maks. 0,1, 15% isinmə', 'az epoxada yüksək dəqiqlik'],
       ['Weight decay', '5·10⁻⁴', 'L2 regulyarizasiya'],
       ['İtki funksiyası', 'cross-entropy, label smoothing 0,1', 'həddən artıq əminliyin qarşısını alır'],
       ['Batch / epoxa', '128 / 40', '352 addım × 40 = 14 080 addım'],
       ['Hesablama dəqiqliyi', 'bfloat16 autocast (GPU)', 'sürət; dəqiqliyə təsiri yoxdur'],
       ['Model seçimi', 'ən yüksək validation dəqiqliyi', 'test dəstinə baxılmır'],
       ['Təkrarlana bilmə', 'seed 42, deterministik cuDNN', 'hər işə salmada eyni nəticə']], [3.8, 5.6, 6.2], size=10)
P('**Label smoothing** [12] hədəf vektorunu yumşaldır: ε = 0,1 olduqda düzgün sinfin hədəf ehtimalı 1 əvəzinə 0,91, qalan hər sinfinki isə 0,01 olur. Bu, modelin öyrətmə şəkillərinə 100% əminliklə “yapışmasına” imkan vermir. Hər epoxadan sonra validation dəqiqliyi yoxlanılır və ən yaxşı çəkilər saxlanılır.')

H2('5.2. OneCycle öyrənmə sürəti cədvəli')
f10 = fig(S_(14), 'Öyrətmə zamanı öyrənmə sürətinin dəyişməsi (OneCycle)', 11.5)
P(f'OneCycle cədvəlində [10] öyrənmə sürəti 0,004-dən başlayır, ilk 6 epoxada (öyrətmənin 15%-i) 0,1-ə qədər qalxır, sonra kosinus əyrisi ilə demək olar ki, sıfıra enir (Şəkil {f10}). Yüksək sürət mərhələsi modeli itki funksiyasının geniş, “düz” minimumlarına aparır ki, bu da yaxşı ümumiləşdirmə ilə bağlıdır; sonda kiçik sürət isə dəqiq yığılmanı təmin edir. Ən yüksək validation dəqiqliyi ({pc(VGG["val_dəq"])}%) {R["history"]["vgg_cnn"]["best_epoch"]}-cu epoxada alınıb.')

H2('5.3. Öyrənmə əyriləri')
f11 = fig(F_('04_oyrenme_eyrileri.png'), 'Hər iki modelin öyrənmə əyriləri: itki və dəqiqlik', 15.5)
P(f'Şəkil {f11} hər iki modelin real öyrənmə tarixçəsini göstərir. Sadə CNN-in öyrətmə dəqiqliyi 98%-ə qədər qalxır, validation dəqiqliyi isə 4-cü epoxadan sonra 70% ətrafında dayanır, validation itkisi 6-cı epoxadan sonra artmağa başlayır. Bu, klassik **overfitting**-dir: model ümumi qanunauyğunluqları deyil, konkret öyrətmə şəkillərini əzbərləyir.')
P('VGG modelində augmentasiya və dropout səbəbindən öyrətmə dəqiqliyi daha yavaş artır, amma validation onu yaxından izləyir. Ədalətli müqayisə üçün öyrətmə dəqiqliyi hər iki model üçün augmentasiyasız şəkillərdə, saxlanmış ən yaxşı çəkilərlə yenidən ölçülüb (Cədvəl 6).')
table('Overfitting-in ölçülməsi: augmentasiyasız öyrətmə dəqiqliyi ilə validation arasındakı fərq',
      [['Model', 'Train (augmentasiyasız), %', 'Validation, %', 'Fərq, faiz bəndi'],
       ['Sadə CNN', '97,35', pc(SIMPLE['val_dəq']), '+25,8'], ['VGG tipli CNN', '98,57', pc(VGG['val_dəq']), '+6,0']],
      [4.2, 4.4, 3.4, 3.6], hl=(2,))
P('Regulyarizasiya (augmentasiya, dropout, weight decay və label smoothing) öyrətmə ilə validation arasındakı fərqi 25,8 faiz bəndindən 6,0 faiz bəndinə endirir. 20-ci epoxa ətrafındakı müvəqqəti enmə yüksək öyrənmə sürəti dövrünə düşür; sürət azaldıqca əyri sabitləşir.')

# ====================================================================== 6 evaluation
H1('6. Modelin qiymətləndirilməsi')
H2('6.1. Test nəticələri')
P('Hər iki model ən yaxşı validation çəkiləri ilə, öyrətmə zamanı heç vaxt görmədiyi 10 000 test şəklində qiymətləndirilib (Cədvəl 7).')
table('Test dəstində nəticələr (10 000 şəkil)',
      [['Model', 'Parametr', 'Train, %', 'Val, %', 'Test, %', 'Top-3, %', 'Test itkisi', 'Vaxt, s'],
       *[[m['model'], num(m['parametr']), pc(m['train_dəq']), pc(m['val_dəq']), pc(m['test_dəq']), pc(m['test_top3']), az(m['test_itki'], 3), f'{m["vaxt_s"]:.0f}'] for m in (SIMPLE, VGG)]],
      [3.0, 2.0, 1.6, 1.6, 1.6, 1.7, 1.8, 1.4], size=10, hl=(2,))
P(f'VGG modeli **{pc(VGG["test_dəq"])}%** dəqiqlik və {pc(VGG["test_top3"])}% top-3 dəqiqlik göstərir. Test itkisi {az(SIMPLE["test_itki"], 3)}-dən {az(VGG["test_itki"], 3)}-ə, yəni {az(SIMPLE["test_itki"] / VGG["test_itki"], 1)} dəfə azalır. Validation ({pc(VGG["val_dəq"])}%) və test ({pc(VGG["test_dəq"])}%) nəticələri arasında cəmi {az((VGG["test_dəq"] - VGG["val_dəq"]) * 100)} faiz bəndi fərq var: bu, model seçimində test məlumatının sızmadığını və ölçmənin etibarlı olduğunu göstərir. Əsas fikir: fərqi parametr sayı deyil, arxitektura və öyrətmə qərarları yaradır.')

H2('6.2. Siniflər üzrə metrikalar')
P('Sinif səviyyəsində üç metrika istifadə olunur. **Precision** – model “X” dediyi şəkillərin neçə faizi həqiqətən X-dir; **recall** – həqiqi X şəkillərinin neçə faizini model tapıb; **F1** – onların harmonik ortası: F1 = 2 · P · R / (P + R).')
order = sorted(range(10), key=lambda i: -PC[EN[i]]['f1-score'])
table('Siniflər üzrə precision, recall və F1 (VGG modeli, F1-ə görə sıralanıb)',
      [['Sinif', 'Precision', 'Recall', 'F1']] + [[AZ[i], az(PC[EN[i]]['precision'], 3), az(PC[EN[i]]['recall'], 3), az(PC[EN[i]]['f1-score'], 3)] for i in order],
      [4.5, 3.2, 3.2, 3.2], hl=(9, 10))
fig(F_('05_sinifler_uzre_deqiqlik.png'), 'Siniflər üzrə test dəqiqliyi', 13)
P('Gəmi və avtomobil ən asan siniflərdir (F1 ≈ 0,96). Ən çətini pişikdir (recall 84,8%), ondan sonra it gəlir. Siniflər balanslı olduğu üçün makro və çəkili F1 eynidir: 0,929.')

H2('6.3. Qarışıqlıq matrisi')
f14 = fig(F_('06_qarisiqliq_matrisi.png'), 'Qarışıqlıq matrisi: sətirlər həqiqi sinif, sütunlar proqnozdur', 13)
tc = R['top_confusions']
table('Ən çox rast gəlinən səhvlər',
      [['Həqiqi sinif', 'Proqnoz', 'Şəkil sayı']] + [[AZ[EN.index(t['true'])], AZ[EN.index(t['pred'])], t['count']] for t in tc[:6]],
      [5, 5, 3], hl=(1, 2))
P(f'Matrisin diaqonalı güclüdür, səhvlər isə bir neçə xanada toplanır (Şəkil {f14}). 10 000 test şəklindən 713-ü səhv təsnif olunub və onların 137-si, yəni təxminən beşdə biri, pişik ilə it arasındadır. Sonra avtomobil ilə yük maşını (55 şəkil) və təyyarə ilə gəmi gəlir: sonuncuların fonu çox vaxt mavi səma və ya sudur. Bu cütlər vizual olaraq bir-birinə ən yaxın siniflərdir.')

H2('6.4. Səhv analizi')
fig(F_('08_en_emin_sehvler.png'), 'Modelin ən yüksək əminliklə etdiyi səhvlər', 15)
P('Modelin ən əmin olduğu səhvlərə baxdıqda üç qrup görünür:', keep=True)
L(['**Qeyri-müəyyən şəkillər.** Bəzi şəkilləri insan da çətin ayırar, bir neçəsinin etiketi şübhəlidir: məsələn, “pişik” etiketli şəkil görünüşcə yaşıl qurbağaya oxşayır.',
   '**Kontekst yanıldır.** Model bəzən obyektə deyil, fona baxır: su fonunda təyyarə “gəmi”, səmada yelkənli gəmi “təyyarə” kimi təsnif olunur.',
   '**Həddən artıq əminlik.** Label smoothing istifadə olunsa da, model səhv cavablarda 90–98% əminlik göstərir, yəni ehtimalların kalibrlənməsi hələ mükəmməl deyil.'])

# ====================================================================== 7 visualisation
H1('7. Modelin qərarlarının vizuallaşdırılması', new_page=False)
H2('7.1. Xüsusiyyət xəritələri və filtrlər')
fig(F_('10_xususiyyet_xeriteleri.png'), 'Düzgün tanınmış at şəkli üçün hər blokun ən aktiv kanalları', 15)
P('Düzgün tanınmış at şəkli modeldən keçirilib və hər blokun ən aktiv kanalları göstərilib. Birinci blok 32×32 ölçüdə kənarları və teksturanı tutur: kanallardan birində atın konturu aydın görünür. İkinci blok 16×16 ölçüdə daha seçicidir və ayrı hissələrə (bel, ayaq fraqmentləri) reaksiya verir. Üçüncü blok 8×8 ölçüdə artıq detal göstərmir, amma bütün kanallar obyektin yerləşdiyi bölgədə aktivləşir. Bu, 1.3-cü bölmədə təsvir olunan xüsusiyyət iyerarxiyasını öz modelimizdə təsdiqləyir.')
fig(F_('09_filtrler.png'), 'Birinci konvolyusiya qatının 64 filtri (3×3×3)', 10)
P('Birinci qatın filtrləri rəng keçidləri və müxtəlif istiqamətli kənar detektorlarıdır, yəni model 1.2-ci bölmədəki əl ilə qurulmuş nümunəyə bənzər filtrləri özü öyrənib.')

H2('7.2. Grad-CAM: model şəklin hansı hissəsinə baxır?')
P('Grad-CAM [8] modelin qərarını vizual izah edir. Alqoritm üç addımdan ibarətdir:', keep=True)
L(['proqnoz edilən sinfin logitinin son konvolyusiya qatının hər xəritəsinə görə qradiyenti hesablanır və fəza üzrə ortalanır: αₖ = mean(∂yᶜ / ∂Aₖ);',
   'xəritələr bu çəkilərlə toplanır və mənfi təsirlər atılır: CAM = ReLU(Σ αₖ · Aₖ);',
   '8×8 nəticə bilinear interpolyasiya ilə 32×32 ölçüyə böyüdülür və şəklin üstünə çəkilir.'], numbered=True)
fig(F_('11_gradcam.png'), 'Grad-CAM diqqət xəritələri: hər sinifdən bir düzgün tanınmış şəkil', 15.5)
P('İsti bölgələr təyyarənin gövdəsində, quşun bədənində, itin başında, yük maşınının kabinəsindədir. Yəni model düzgün tanıdığı şəkillərdə həqiqətən obyektin özünə baxır, fona yox.')

H2('7.3. t-SNE: öyrənilmiş xüsusiyyət fəzası')
f19 = fig(F_('12_tsne.png'), 'GAP vektorlarının (256 ölçü) t-SNE ilə iki ölçüyə proyeksiyası, 2 000 test şəkli', 13)
P(f'Təsnifatçıdan əvvəlki 256 ölçülü xüsusiyyət vektorları 2 000 test şəkli üçün t-SNE [13] metodu ilə iki ölçüyə endirilib (Şəkil {f19}). Model sinif adlarını bilmədən elə təmsilçilik öyrənib ki, on sinif ayrı, sıx çoxluqlar əmələ gətirir. Daha maraqlısı: avtomobil, yük maşını, gəmi və təyyarə bir tərəfdə, heyvanlar isə digər tərəfdə yerləşir. Pişik və it çoxluqları bitişikdir və bu, qarışıqlıq matrisindəki ən böyük səhv cütü ilə üst-üstə düşür.')

# ====================================================================== 8 conclusions
H1('Nəticə')
P('İşdə CIFAR-10 bazasında 10 sinifli şəkil təsnifatı üçün VGG tipli konvolyusiya neyron şəbəkəsi hazırlanıb, sadə baza modellə müqayisə olunub və qərarları vizuallaşdırma metodları ilə izah edilib. Əsas nəticələr:', keep=True)
L([f'**Arxitektura həlledicidir.** Əsas model baza modeldən cəmi {az(VGG["parametr"] / SIMPLE["parametr"], 1)} dəfə böyükdür, amma test dəqiqliyi {az(gain, 1)} faiz bəndi yüksəkdir: {pc(SIMPLE["test_dəq"])}% → {pc(VGG["test_dəq"])}%. Fərqi dərinlik, BatchNorm, GAP və regulyarizasiya yaradır.',
   '**Overfitting nəzarətdədir.** Augmentasiyasız öyrətmə dəqiqliyi ilə validation arasındakı fərq 25,8 faiz bəndindən 6,0 faiz bəndinə enib.',
   f'**Ölçmə etibarlıdır.** Validation ({pc(VGG["val_dəq"])}%) və test ({pc(VGG["test_dəq"])}%) arasındakı fərq cəmi {az((VGG["test_dəq"] - VGG["val_dəq"]) * 100)} faiz bəndidir.',
   f'**Öyrətmə səmərəlidir.** OneCycle və GPU-da augmentasiya sayəsində 40 epoxa təxminən {VGG["vaxt_s"]:.0f} saniyə çəkir.',
   '**Model obyektə baxır.** Grad-CAM və t-SNE modelin obyektin özünə diqqət yetirdiyini və semantik cəhətdən mənalı təmsilçilik öyrəndiyini göstərir.'], numbered=True)
P('**Məhdudiyyətlər.** Hər model bir dəfə, bir seed ilə öyrədilib, ona görə nəticənin seed-dən asılı dəyişkənliyi ölçülməyib. 32×32 ayırdetmə incə detalları itirir və bu, pişik-it səhvlərinin əsas səbəbidir. Ehtimalların kalibrlənməsi yoxlanılmayıb, model yalnız CIFAR-10 üzərində sınaqdan keçirilib.')
P('**Növbəti addımlar.** Residual bağlantılar əlavə etmək (ResNet-18 CIFAR-10-da adətən təxminən 95% verir), Cutout və MixUp kimi güclü augmentasiya, test zamanı augmentasiya (TTA) və bir neçə seed ilə təkrarlama nəticəni həm yaxşılaşdırar, həm də daha etibarlı edər.')

# ====================================================================== references
H1('Ədəbiyyat')
REFS = ['Goodfellow I., Bengio Y., Courville A. Deep Learning. – MIT Press, 2016.',
        'Ioffe S., Szegedy C. Batch normalization: Accelerating deep network training by reducing internal covariate shift // Proceedings of ICML. – 2015. – P. 448–456.',
        'Krizhevsky A. Learning multiple layers of features from tiny images: Technical report. – University of Toronto, 2009.',
        'Krizhevsky A., Sutskever I., Hinton G. E. ImageNet classification with deep convolutional neural networks // Advances in NeurIPS 25. – 2012. – P. 1097–1105.',
        'LeCun Y., Bottou L., Bengio Y., Haffner P. Gradient-based learning applied to document recognition // Proceedings of the IEEE. – 1998. – Vol. 86, No. 11. – P. 2278–2324.',
        'Lin M., Chen Q., Yan S. Network in network // Proceedings of ICLR. – 2014.',
        'Paszke A. et al. PyTorch: An imperative style, high-performance deep learning library // Advances in NeurIPS 32. – 2019. – P. 8024–8035.',
        'Selvaraju R. R. et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization // Proceedings of ICCV. – 2017. – P. 618–626.',
        'Simonyan K., Zisserman A. Very deep convolutional networks for large-scale image recognition // Proceedings of ICLR. – 2015.',
        'Smith L. N., Topin N. Super-convergence: Very fast training of neural networks using large learning rates // Proceedings of SPIE. – 2019. – Vol. 11006.',
        'Srivastava N., Hinton G., Krizhevsky A., Sutskever I., Salakhutdinov R. Dropout: A simple way to prevent neural networks from overfitting // JMLR. – 2014. – Vol. 15. – P. 1929–1958.',
        'Szegedy C., Vanhoucke V., Ioffe S., Shlens J., Wojna Z. Rethinking the Inception architecture for computer vision // Proceedings of CVPR. – 2016. – P. 2818–2826.',
        'van der Maaten L., Hinton G. Visualizing data using t-SNE // JMLR. – 2008. – Vol. 9. – P. 2579–2605.']
for i, ref in enumerate(REFS, 1):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(0.8); p.paragraph_format.first_line_indent = Cm(-0.8)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(0.8))
    p.add_run(f'{i}.\t{ref}')

# ====================================================================== table of contents
anchor = toc_head
for lvl, t in HEADINGS:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0 if lvl == 1 else 0.8)
    p.paragraph_format.space_after = Pt(5 if lvl == 1 else 3)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(16.5), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    r = p.add_run(t); r.bold = lvl == 1
    p.add_run('\t' + str(TOC.get(t, '…')))
    anchor._p.addnext(p._p); anchor = p

z = doc.settings.element.find(qn('w:zoom'))
if z is not None:
    z.set(qn('w:percent'), '100')
doc.save(OUT)
json.dump([t for _, t in HEADINGS], open(os.path.join(HERE, 'headings.json'), 'w', encoding='utf-8'), ensure_ascii=False)
print(OUT, 'figures', FIG_NO[0], 'tables', TAB_NO[0])
