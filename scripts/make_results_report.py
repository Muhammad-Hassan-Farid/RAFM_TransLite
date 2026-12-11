# Rebuild the .docx results report:  pip install python-docx;  python scripts/make_results_report.py RAFM_3seeds_outputs
"""Build the RAFM-TransLite 3-seed results report (.docx) from RAFM_3seeds_outputs/."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

O = Path(sys.argv[1])
OUT = O / "RAFM_3seeds_Results_Report.docx"
DS = ["isic2016", "isic2017"]
NAME = {"isic2016": "ISIC 2016", "isic2017": "ISIC 2017"}
SEEDS = [1, 42, 123]
M = ["dice", "jaccard", "acc", "sens", "spec"]
MN = {"dice": "Dice", "jaccard": "Jaccard", "acc": "Accuracy", "sens": "Sensitivity", "spec": "Specificity"}

# ------------------------------------------------------------------ data
info = {d: json.loads((O / f"1_data_audit/{d}/split_info.json").read_text()) for d in DS}
audit = pd.read_csv(O / "1_data_audit/audit_summary.csv", index_col=0)
cfg = json.loads((O / "3_training_runs/isic2016/train_config.json").read_text())
per = pd.read_csv(O / "4_results/per_seed_test_metrics.csv")
res, pim = {}, {}
for d in DS:
    for s in SEEDS:
        run = O / f"3_training_runs/{d}/rafm_translite/seed{s}"
        res[d, s] = json.loads((run / "results.json").read_text())
        h = pd.read_csv(run / "history.csv")
        res[d, s]["epochs_run"] = len(h)
        res[d, s]["train_min"] = h.time_s.sum() / 60
        pim[d, s] = pd.read_csv(run / "test_per_image.csv").set_index("id")
wall = {}
for d in DS:
    for line in (O / f"3_training_runs/{d}/console.log").read_text().splitlines():
        if line.startswith("finished in"):
            wall[d] = float(line.split()[2])

def ms(v, k=4):
    v = np.asarray(v, float)
    return f"{v.mean():.{k}f} ± {v.std(ddof=1):.{k}f}"

S = {d: per[per.dataset == d] for d in DS}
mean = {d: {m: S[d][m].mean() for m in M} for d in DS}
sd = {d: {m: S[d][m].std(ddof=1) for m in M} for d in DS}

# per-image analysis (across seeds)
ana = {}
for d in DS:
    dice = pd.concat({s: pim[d, s].dice for s in SEEDS}, axis=1)
    fail = dice < 0.5
    corr = dice.corr().values[np.triu_indices(3, 1)]
    origin = dice.mean(axis=1).groupby(dice.index.str[:2]).mean()
    n_origin = dice.index.str[:2].value_counts()
    ana[d] = dict(median=[pim[d, s].dice.median() for s in SEEDS],
                  p10=[pim[d, s].dice.quantile(.1) for s in SEEDS],
                  n_fail=[int(fail[s].sum()) for s in SEEDS], n=len(dice),
                  fail_all=int(fail.all(axis=1).sum()), fail_any=int(fail.any(axis=1).sum()),
                  corr_lo=corr.min(), corr_hi=corr.max(),
                  dice_te=origin.get("te", np.nan), dice_tr=origin.get("tr", np.nan),
                  n_te=int(n_origin.get("te", 0)), n_tr=int(n_origin.get("tr", 0)))

# ------------------------------------------------------------------ document helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Cm(2.2))
TEXT_W = 21.0 - 4.4  # cm

BLUE = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x55, 0x55, 0x55)
st = doc.styles
st["Normal"].font.name = "Arial"
st["Normal"].font.size = Pt(10.5)
st["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.15
for name, size, before, after in (("Title", 20, 0, 4), ("Heading 1", 14, 16, 6), ("Heading 2", 11.5, 12, 4)):
    s = st[name]
    s.font.name, s.font.size, s.font.bold, s.font.color.rgb = "Arial", Pt(size), True, BLUE
    s.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
    rf = s.element.rPr.rFonts
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), "Arial")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
    s.paragraph_format.keep_with_next = True
st["Title"].font.italic = False
# remove the Title style's bottom border line spacing quirks
for name in ("List Bullet",):
    st[name].font.name = "Arial"
    st[name].font.size = Pt(10.5)
    st[name].paragraph_format.space_after = Pt(3)


def para(text="", bold_lead=None, size=None, color=None, italic=False, align=None, after=None, style=None):
    p = doc.add_paragraph(style=style)
    if bold_lead:
        r = p.add_run(bold_lead)
        r.bold = True
    r = p.add_run(text)
    r.italic = italic
    if size:
        for run in p.runs:
            run.font.size = Pt(size)
    if color:
        for run in p.runs:
            run.font.color.rgb = color
    if align:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def bullet(text, bold_lead=None):
    return para(text, bold_lead=bold_lead, style="List Bullet")


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def cell_margins(table, top=50, bottom=50, left=90, right=90):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for k, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        e = OxmlElement(f"w:{k}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    look = tblPr.find(qn("w:tblLook"))  # schema order: ... tblLayout, tblCellMar, tblLook ...
    if look is not None:
        look.addprevious(mar)
    else:
        tblPr.append(mar)


def table(header, rows, widths_cm, align_right_from=1, bold_rows=(), font=9.5):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    cell_margins(t)
    for r_i, row in enumerate([header] + rows):
        for c_i, val in enumerate(row):
            c = t.cell(r_i, c_i)
            c.width = Cm(widths_cm[c_i])
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(str(val))
            run.font.size = Pt(font)
            if r_i == 0:
                run.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                shade(c, "1F3A5F")
            elif (r_i - 1) in bold_rows:
                run.bold = True
                shade(c, "E8EEF6")
            if c_i >= align_right_from and r_i > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            elif c_i >= align_right_from:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    # header row repeats across pages
    trPr = t.rows[0]._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trPr.append(h)
    for col, w in zip(t.columns, widths_cm):
        col.width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def caption(text):
    p = para(text, italic=True, size=9, color=GREY, after=10)
    return p


def table_caption(text):
    p = para(text, size=9.5, color=BLUE, after=4)
    p.runs[0].bold = True
    p.paragraph_format.keep_with_next = True
    return p


def figure(path, width_cm, cap):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(cap)


def page_number_footer():
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("RAFM-TransLite on ISIC 2016 and ISIC 2017 — three-seed results   |   page ")
    r.font.size, r.font.color.rgb = Pt(8.5), GREY
    for kind, txt in (("begin", None), ("instr", " PAGE "), ("end", None)):
        run = p.add_run()
        run.font.size, run.font.color.rgb = Pt(8.5), GREY
        if kind == "instr":
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = txt
        else:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), kind)
        run._r.append(e)


page_number_footer()

# ------------------------------------------------------------------ title
doc.add_paragraph("RAFM-TransLite on ISIC 2016 and ISIC 2017: three-seed results", style="Title")
para(f"Results report  ·  7 December 2026  ·  model rafm_translite (811,091 parameters)  ·  seeds {', '.join(map(str, SEEDS))}",
     size=9.5, color=GREY, after=12)

# ------------------------------------------------------------------ 1 summary
doc.add_heading("1  Summary", level=1)
para("RAFM-TransLite was trained and tested separately on ISIC 2016 and ISIC 2017, three times per dataset "
     f"with training seeds {', '.join(map(str, SEEDS))}. Each dataset's images were pooled and split by lesion into "
     "70% train, 10% validation and 20% test. Test scores (per-image metrics, mean ± SD over the three seeds):")
for d in DS:
    bullet(f"Dice {ms(S[d].dice)}, Jaccard {ms(S[d].jaccard)}, sensitivity {ms(S[d].sens)}, "
           f"specificity {ms(S[d].spec)} on {info[d]['n_test']} test lesions.", bold_lead=f"{NAME[d]}: ")
bullet(f"Results are stable across seeds: the Dice SD is at most {max(sd[d]['dice'] for d in DS):.4f}, "
       f"and every seed lies within {max(S[d].dice.max() - S[d].dice.min() for d in DS):.4f} Dice of the others.",
       bold_lead="Seed stability: ")
bullet("The supplied train folders contained copies of the official test images (all 379 for ISIC 2016 and all 600 for "
       "ISIC 2017). The copies were removed before splitting, apart from one ISIC 2016 image that stayed in the training "
       "partition together with its original. No test-partition image appears in training (Section 2.1).",
       bold_lead="Data correction: ")
bullet("These numbers come from a random split of the pooled data, not from the official ISIC test sets, so they "
       "cannot be compared directly with published official-split results (Section 6).", bold_lead="Comparability: ")

table_caption("Table 1. Test results, mean ± SD over seeds 1, 42 and 123 (per-image metrics)")
table(["Dataset", "Test lesions"] + [MN[m] for m in M],
      [[NAME[d], str(info[d]["n_test"])] + [ms(S[d][m]) for m in M] for d in DS],
      [2.2, 1.9, 2.5, 2.5, 2.5, 2.5, 2.5], align_right_from=1, font=9)

# ------------------------------------------------------------------ 2 data
doc.add_heading("2  Data", level=1)
doc.add_heading("2.1  Data integrity check", level=2)
para("Both train folders are pre-augmented: lesion g is stored as copies at ids g + k·N "
     "(ISIC 2016: 900 lesions × 6 copies; ISIC 2017: 2000 lesions × 4 copies; rotations, flips and colour changes). "
     "Each training image and mask was compared with the other copies of its lesion and with every official test image, "
     "allowing flips and 90°/45° rotations. The check found three kinds of problem:")
bullet(f"ISIC 2016 train ids 5022–5400 are the 379 official test images, each paired with the mask of a different "
       f"(training) lesion. {int(audit.loc['excluded: test_image_wrong_mask', 'isic2016'])} items were flagged in this group.",
       bold_lead="Test images with wrong masks: ")
bullet(f"ISIC 2017 train ids 7401–8000 are the 600 official test images together with their test masks "
       f"({int(audit.loc['excluded: test_image_with_test_mask', 'isic2017'])} flagged in this group). Training on them would leak "
       "the test set into training.", bold_lead="Test images with their own masks: ")
bullet(f"{int(audit.loc['excluded: duplicate_of_test_lesion', 'isic2016']) // 6} ISIC 2016 lesions and "
       f"{int(audit.loc['excluded: duplicate_of_test_lesion', 'isic2017']) // 4} ISIC 2017 lesions in the train folders "
       "are the same lesion as an official test image (sometimes with different colour processing).",
       bold_lead="Train lesions that duplicate test lesions: ")
para("A training image counted as matching a test image when its correlation was at least 0.97. Visual inspection showed "
     "that matches at 0.95–0.96 were different lesions, while those at 0.97 and above were the same lesion. Planted test "
     "copies were dropped, because the test folder already holds those images. Train lesions that duplicate a test image "
     "were merged with it into one lesion, so that lesion falls into a single partition.")
para("One exception: train id 5346 (ISIC 2016) is a planted copy of test image 55. It was not dropped, because it closely "
     "resembles the other copies of lesion 846, which is itself a duplicate of test image 55. All three (test image 55, "
     "lesion 846 and id 5346) were therefore merged into one lesion, which went to the training partition, so nothing "
     "leaks into validation or test. The only effect is that one of the 3,790 ISIC 2016 training images carries lesion "
     "846's mask, which fits test image 55 only approximately.")
table_caption("Table 2. Effect of the integrity check")
table(["", "ISIC 2016", "ISIC 2017"],
      [["Images in train folder", "5,400", "8,000"],
       ["Images in test folder", "379", "600"],
       ["Planted test copies dropped from the train folder",
        f"{info['isic2016']['dropped_planted_test_copies']}", f"{info['isic2017']['dropped_planted_test_copies']}"],
       ["Train lesions merged with a duplicate test lesion",
        f"{int(audit.loc['excluded: duplicate_of_test_lesion', 'isic2016']) // 6}",
        f"{int(audit.loc['excluded: duplicate_of_test_lesion', 'isic2017']) // 4}"],
       ["Distinct lesions after cleaning", f"{info['isic2016']['n_lesions']:,}", f"{info['isic2017']['n_lesions']:,}"]],
      [9.0, 3.4, 3.4])
figure(O / "2_mismatch_samples/isic2016/test_image_wrong_mask/01_train5075_test326.png", 13.5,
       "Figure 1. Example of a planted test image (ISIC 2016). Left: train id 5075 with the mask it is paired with "
       "(red), which does not fit the lesion. Centre: the lesion that belongs in that slot, with the same mask (green). "
       "Right: official test image 326, identical to train id 5075, with its own test mask (blue). Twelve further "
       "examples per category are in 2_mismatch_samples/.")

doc.add_heading("2.2  Train / validation / test split", level=2)
para("For each dataset separately, the cleaned train-folder lesions and the test-folder images were pooled. The lesions "
     "were then shuffled with split seed 42 and divided into 70% train, 10% validation and 20% test. All copies of a "
     "lesion stay in one partition. Validation and test hold one image per lesion: the test-folder image when the lesion "
     "has one, otherwise the un-rotated copy whose colour statistics are closest to the test folder. Training uses every "
     "augmented copy of its lesions. The same split was used for all three training seeds.")
table_caption("Table 3. Split sizes")
src = {d: info[d]["lesion_source"] for d in DS}
table(["Dataset", "Lesions", "Train images (lesions)", "Validation", "Test", "Test lesions from official test folder"],
      [[NAME[d], f"{info[d]['n_lesions']:,}", f"{info[d]['n_train']:,} ({info[d]['train_lesions']:,})",
        str(info[d]["n_val"]), str(info[d]["n_test"]),
        f"{src[d]['test']['from_test_folder']} of {info[d]['n_test']}"] for d in DS],
      [2.2, 1.8, 3.4, 2.1, 1.6, 4.3])

# ------------------------------------------------------------------ 3 protocol
doc.add_heading("3  Training protocol", level=1)
para("Training used the package's own code (train.py and rafm/ddp.py) with its default settings, which were the same for "
     "both datasets and all seeds. The only thing varied between runs was the training seed.")
mk = cfg["model_kwargs"]
table_caption("Table 4. Training settings")
table(["Setting", "Value"],
      [["Model", f"rafm_translite, 811,091 trainable parameters; encoder widths {tuple(mk['widths'])}, "
                 f"FMTB depth {mk['fmtb_depth']}, window {mk['window']}, {mk['heads']} heads"],
       ["Input", "256 × 256 RGB, scaled to [0, 1]; no on-the-fly augmentation (train folder is pre-augmented)"],
       ["Batch", f"{cfg['batch_size']} global = 2 GPUs × 12, DistributedDataParallel with SyncBatchNorm"],
       ["Optimiser", f"Adam, learning rate {cfg['lr']:g}, betas (0.9, 0.999); full fp32 (no mixed precision)"],
       ["Loss", f"BCE × {cfg['bce_weight']} + soft Dice × {cfg['dice_weight']}"],
       ["Epochs / early stopping", f"at most {cfg['max_epochs']}; stop after {cfg['patience']} epochs without validation-loss "
                                   f"improvement, counted from epoch {cfg['start_from']}"],
       ["Checkpoint", "epoch with the lowest validation loss"],
       ["Prediction threshold", f"{cfg['threshold']}"],
       ["Training seeds", ", ".join(map(str, SEEDS))],
       ["Hardware / time", f"2 × NVIDIA RTX PRO 6000 Blackwell; {wall['isic2016']:.1f} min for the three ISIC 2016 runs, "
                           f"{wall['isic2017']:.1f} min for the three ISIC 2017 runs"]],
      [4.2, 12.4], align_right_from=99)
para("Metrics are computed per test image at the 0.5 threshold and then averaged over the test set. Pixel-pooled "
     "(global) metrics, which sum pixels over the whole test set, are reported in Table 6.")

# ------------------------------------------------------------------ 4 results
doc.add_heading("4  Results", level=1)
table_caption("Table 5. Test results per seed (per-image metrics)")
rows, bold = [], []
for d in DS:
    for s in SEEDS:
        r = S[d][S[d].seed == s].iloc[0]
        rows.append([NAME[d], str(s), str(int(r.best_epoch)), str(res[d, s]["epochs_run"])] + [f"{r[m]:.4f}" for m in M])
    bold.append(len(rows))
    rows.append([NAME[d], "mean ± SD", f"{S[d].best_epoch.mean():.1f}", ""] + [ms(S[d][m]) for m in M])
table(["Dataset", "Seed", "Best epoch", "Epochs run"] + [MN[m] for m in M], rows,
      [1.9, 1.7, 1.3, 1.3, 2.1, 2.1, 2.1, 2.1, 2.0], align_right_from=1, bold_rows=bold, font=8.5)
para(f"On ISIC 2016 the three seeds reach Dice {', '.join(f'{v:.4f}' for v in S['isic2016'].dice)}, "
     f"and on ISIC 2017 {', '.join(f'{v:.4f}' for v in S['isic2017'].dice)}. The selected checkpoints come from "
     f"epochs {int(S['isic2016'].best_epoch.min())}–{int(S['isic2016'].best_epoch.max())} (ISIC 2016) and "
     f"{int(S['isic2017'].best_epoch.min())}–{int(S['isic2017'].best_epoch.max())} (ISIC 2017). "
     "Every run stopped early, well before the 200-epoch limit.")

table_caption("Table 6. Pixel-pooled (global) test metrics, mean ± SD over seeds")
table(["Dataset"] + [MN[m] for m in M],
      [[NAME[d]] + [ms([res[d, s]["test"][f"global_{m}"] for s in SEEDS]) for m in M] for d in DS],
      [2.6, 2.8, 2.8, 2.8, 2.8, 2.8])
para(f"ISIC 2016 scores higher than ISIC 2017 on every metric except specificity, which is about the same "
     f"({mean['isic2016']['spec']:.4f} vs {mean['isic2017']['spec']:.4f}). The gap is largest for Dice "
     f"({mean['isic2016']['dice'] - mean['isic2017']['dice']:.4f}) and Jaccard "
     f"({mean['isic2016']['jaccard'] - mean['isic2017']['jaccard']:.4f}).")
figure(O / "5_figures/test_metrics_by_seed.png", TEXT_W,
       "Figure 2. Test metrics per seed (dots) with mean (bar) and SD (error bar). Note that the y-axes do not start at zero.")
figure(O / "5_figures/validation_curves.png", TEXT_W,
       "Figure 3. Validation Dice per epoch for each seed. The dot marks the checkpoint that was kept (lowest "
       "validation loss), which is not always the epoch with the highest validation Dice.")

# ------------------------------------------------------------------ 5 error analysis
doc.add_heading("5  Error analysis", level=1)
table_caption("Table 7. Distribution of per-image test Dice (mean over seeds of each statistic)")
table(["Dataset", "Test images", "Mean", "Median", "10th percentile", "Images with Dice < 0.5",
       "Dice < 0.5 in all 3 seeds"],
      [[NAME[d], str(ana[d]["n"]), f"{mean[d]['dice']:.4f}", f"{np.mean(ana[d]['median']):.4f}",
        f"{np.mean(ana[d]['p10']):.4f}", f"{np.mean(ana[d]['n_fail']):.1f}", str(ana[d]["fail_all"])] for d in DS],
      [2.2, 1.9, 1.7, 1.7, 2.4, 3.2, 3.5])
bullet(f"The median image scores well above the mean (ISIC 2016 {np.mean(ana['isic2016']['median']):.3f}, ISIC 2017 "
       f"{np.mean(ana['isic2017']['median']):.3f}). The mean is pulled down by a small number of failures.",
       bold_lead="A few failures lower the mean: ")
bullet(f"Per-image Dice correlates between seeds (r = {min(ana[d]['corr_lo'] for d in DS):.2f}–"
       f"{max(ana[d]['corr_hi'] for d in DS):.2f}), and {ana['isic2016']['fail_all']} ISIC 2016 and "
       f"{ana['isic2017']['fail_all']} ISIC 2017 images fail (Dice < 0.5) under all three seeds. "
       "Failures therefore depend on the image rather than on the seed.",
       bold_lead="The same images fail for every seed: ")
bullet("In the worst-case images inspected (Figure 4 and the full panels in 5_figures/predictions/), the model segmented large coloured calibration stickers, or most "
       "of the background on dark skin, as lesion. It also under-segmented a large, pale lesion. These patterns come from "
       "the inspected cases only and were not measured over the whole test set.",
       bold_lead="Failure patterns seen: ")
bullet(f"In ISIC 2017, test lesions originally from the official test folder score lower (mean Dice "
       f"{ana['isic2017']['dice_te']:.3f}, n = {ana['isic2017']['n_te']}) than those from the train folder "
       f"({ana['isic2017']['dice_tr']:.3f}, n = {ana['isic2017']['n_tr']}). In ISIC 2016 the two groups score about "
       f"the same ({ana['isic2016']['dice_te']:.3f} vs {ana['isic2016']['dice_tr']:.3f}). This suggests the official "
       "ISIC 2017 test images are harder, so a score on the official ISIC 2017 test set would probably be lower than "
       "the pooled-split score in Table 1.",
       bold_lead="ISIC 2017 official test images are harder: ")
figure(O / "5_figures/report/isic2016_seed123_best_median_worst_compact.png", 12.0,
       "Figure 4a. ISIC 2016, seed 123 (the median seed): best, median and worst test case. Centre: ground truth "
       "(green) and prediction (red). Right: true positives grey, false positives red, false negatives blue.")
figure(O / "5_figures/report/isic2017_seed1_best_median_worst_compact.png", 12.0,
       "Figure 4b. ISIC 2017, seed 1 (the median seed): best, median and worst test case. Panels as in Figure 4a. "
       "Two-per-category versions for every seed are in 5_figures/predictions/.")

# ------------------------------------------------------------------ 6 limitations
doc.add_heading("6  Limitations", level=1)
bullet("The test partition is a random 20% of the pooled lesions, not the official ISIC 2016 or ISIC 2017 test set. "
       "These numbers cannot be compared directly with published official-split results. The notebook can produce "
       "official-split results with SPLIT_MODE = \"official\".", bold_lead="Not the official test sets: ")
bullet("All runs share one data split (split seed 42). The SD in Tables 1, 5 and 6 reflects only training-seed "
       "variation, not variation between different splits.", bold_lead="One split: ")
bullet("Three seeds give only a rough estimate of the SD.", bold_lead="Three seeds: ")
bullet(f"The ISIC 2016 test partition has {info['isic2016']['n_test']} lesions, so a few hard cases can shift its "
       "mean noticeably.", bold_lead="Small ISIC 2016 test set: ")
bullet("The integrity check relies on image-similarity thresholds (correlation ≥ 0.97 for matching a test image; "
       "≥ 0.80 agreement between copies of a lesion). The thresholds were checked visually on samples, not image by "
       "image. Near-duplicate lesions in other forms, such as different photographs of the same lesion, may remain.",
       bold_lead="Threshold-based check: ")
bullet("ISIC 2017's official 150-image validation set was not in the supplied data. Validation is a random 10% of "
       "pooled lesions for both datasets.", bold_lead="Validation set: ")

# ------------------------------------------------------------------ 7 files
doc.add_heading("7  Reproducibility and files", level=1)
para("Everything is produced by RAFM_3seeds_ISIC2016_ISIC2017.ipynb and saved under RAFM_3seeds_outputs/:")
table(["Folder", "Contents"],
      [["1_data_audit/", "per-image audit with exclusion reasons; split_manifest.json listing every train, validation "
                         "and test file and the lesion → partition map"],
       ["2_mismatch_samples/", "images of the planted test copies and duplicate lesions (12 per category, plus an overview)"],
       ["3_training_runs/", "for each dataset and seed: best.pt, last.pt, history.csv, train.log, results.json, "
                            "test_per_image.csv"],
       ["4_results/", "per_seed_test_metrics.csv, summary_mean_sd.csv, results_table.md"],
       ["5_figures/", "validation curves, per-seed metric chart, best/median/worst prediction panels"]],
      [3.8, 12.8], align_right_from=99)
para("Code: rafm/grouped_isic.py (integrity check and splits), rafm/report.py (exclusion reasons and figures), "
     "scripts/train_from_manifest.py (training from a split manifest), together with the unchanged train.py and rafm/ddp.py.",
     size=9.5)

zoom = doc.settings.element.find(qn("w:zoom"))
if zoom is not None and zoom.get(qn("w:percent")) is None:
    zoom.set(qn("w:percent"), "100")
doc.save(OUT)
print("wrote", OUT)
