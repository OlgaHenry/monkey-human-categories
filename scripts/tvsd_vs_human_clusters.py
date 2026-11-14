#!/usr/bin/env python3
"""
Animals step 1d, the side-by-side Olga asked for (31.10.2026): "left the monkey, right the human; if a shelf is in both of us it is
hardly our culture". Label-free clusters of the same 1654 THINGS concepts from the macaque's IT (GED space, tvsd_brain_clusters.py)
and from human posterior EEG (GED space, T1-23), k = 8, clusters paired by maximum overlap (Hungarian assignment on the
contingency table). Per pair: 6 concepts nearest the monkey cluster centre | up to 4 concepts that sit in BOTH clusters | 6 nearest
the human cluster centre, with sizes, overlap and the chance level of that overlap.
    ~/muse-venv/bin/python -I tvsd_vs_human_clusters.py monkeyN [area]
"""
import os, sys, glob, time, numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from PIL import Image, ImageDraw, ImageFont
MONKEY = sys.argv[1] if len(sys.argv) > 1 else "monkeyN"; AREA = sys.argv[2] if len(sys.argv) > 2 else "IT"
HERE = os.path.dirname(os.path.abspath(__file__)); ts = time.strftime("%Y%m%d_%H%M"); IMG = "/Volumes/Traveling/eeg2026/track1/images/train/training_images"
newest = lambda pat: sorted(f for f in glob.glob(pat) if not os.path.basename(f).startswith("._"))[-1]
LOG = open(f"{HERE}/tvsd_vs_human_clu_{MONKEY}_{AREA}_{ts}.log", "w")
def say(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
Mk = np.load(newest(f"{HERE}/tvsd_clu_{MONKEY}_*.npz"), allow_pickle=False); Hu = np.load(newest(f"{HERE}/t1_brain_ged_*.npz"), allow_pickle=False)
tr_con = list(Mk["tr_con"]); assert tr_con == list(Hu["tr_con"]); n = len(tr_con); kust = Mk["kust"]
Lm, Lh = Mk[f"{AREA}_lab8"], Hu["lab8"]; Sm, Sh = Mk[f"{AREA}_Sc"], Hu["Sc"]
CT = np.array([[int(((Lm == i) & (Lh == j)).sum()) for j in range(1, 9)] for i in range(1, 9)])
nm_, nh_ = np.array([(Lm == i).sum() for i in range(1, 9)]), np.array([(Lh == j).sum() for j in range(1, 9)]); EXP = np.outer(nm_, nh_) / n; ENR = CT / EXP
say(f"{MONKEY} {AREA} k=8 vs human EEG k=8: ARI {adjusted_rand_score(Lm, Lh):.3f}; for each monkey cluster the human cluster with the largest overlap over chance (a human cluster may serve twice):")
pairs = sorted([(g, int(np.argmax(ENR[g - 1])) + 1) for g in range(1, 9)], key=lambda p: -ENR[p[0] - 1, p[1] - 1])
f1 = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22); f2 = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13); f3 = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 14)
def thumb(i, size):
    folder = f"{IMG}/{i + 1:05d}_{tr_con[i]}"; f = sorted(x for x in os.listdir(folder) if x.lower().endswith(".jpg") and not x.startswith("._"))[0]
    im = Image.open(f"{folder}/{f}").convert("RGB"); im.thumbnail((size, size)); bg = Image.new("RGB", (size, size), "white"); bg.paste(im, ((size - im.width) // 2, (size - im.height) // 2)); return bg
T_ = 96; NL, NS, NR = 6, 4, 6; GAP = 28; W = (NL + NS + NR) * T_ + 2 * GAP + 360; ROWH = T_ + 58; H = 8 * ROWH + 120
im = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(im)
dr.text((12, 10), f"The same 1654 THINGS concepts grouped without words by two brains:  macaque {AREA} (TVSD {MONKEY}, 0-200 ms)  |  shared  |  human posterior EEG (Alljoined, 0-633 ms)", fill="black", font=f1)
dr.text((12, 40), f"8 label-free clusters each (GED space, Ward); each monkey cluster is shown with the human cluster it overlaps most over chance; agreement of the two partitions ARI {adjusted_rand_score(Lm, Lh):.2f}. Left: nearest the monkey cluster centre; middle: concepts in both clusters; right: nearest the human cluster centre.", fill="#444", font=f2)
dr.text((12, 58), "O. Henry, Oct 2026. Monkey: Papale et al. 2025 (CC BY). Human: public Alljoined EEG, own readers (T1-23).", fill="#444", font=f2)
y = 90; xL = 20; xS = xL + NL * T_ + GAP; xR = xS + NS * T_ + GAP
for g, h in pairs:
    mm, hh = np.where(Lm == g)[0], np.where(Lh == h)[0]; both = np.intersect1d(mm, hh); ov = len(both); exp = len(mm) * len(hh) / n
    cm, chh = Sm[mm].mean(0), Sh[hh].mean(0)
    nearL = mm[np.argsort(np.linalg.norm(Sm[mm] - cm, axis=1))][:NL]; nearR = hh[np.argsort(np.linalg.norm(Sh[hh] - chh, axis=1))][:NR]
    nearS = both[np.argsort(np.linalg.norm(Sm[both] - cm, axis=1) / (np.linalg.norm(Sm[mm] - cm, axis=1).mean() + 1e-9) + np.linalg.norm(Sh[both] - chh, axis=1) / (np.linalg.norm(Sh[hh] - chh, axis=1).mean() + 1e-9))][:NS] if ov else []
    comp = lambda idx: ", ".join(f"{q} {int((kust[idx] == q).sum())}" for q in ("natural", "human body", "man-made"))
    say(f"  monkey cluster {g} (n={len(mm)}: {comp(mm)}) <-> human cluster {h} (n={len(hh)}: {comp(hh)}): shared {ov} (chance {exp:.0f}, x{ov / exp:.1f}); shared e.g. " + ", ".join(tr_con[i] for i in nearS))
    dr.text((xL, y), f"monkey cluster {g}: {len(mm)} concepts ({comp(mm)})", fill="#b03030", font=f3)
    dr.text((xS, y), f"in both: {ov} (chance {exp:.0f}, x{ov / exp:.1f})", fill="#2a7a2a", font=f3)
    dr.text((xR, y), f"human cluster {h}: {len(hh)} concepts ({comp(hh)})", fill="#2b4ca3", font=f3)
    for j, i in enumerate(nearL): im.paste(thumb(i, T_ - 4), (xL + j * T_, y + 20)); dr.text((xL + j * T_, y + 20 + T_ - 16), tr_con[i].replace("_", " ")[:15], fill="black", font=f2)
    for j, i in enumerate(nearS): im.paste(thumb(i, T_ - 4), (xS + j * T_, y + 20)); dr.text((xS + j * T_, y + 20 + T_ - 16), tr_con[i].replace("_", " ")[:15], fill="black", font=f2)
    for j, i in enumerate(nearR): im.paste(thumb(i, T_ - 4), (xR + j * T_, y + 20)); dr.text((xR + j * T_, y + 20 + T_ - 16), tr_con[i].replace("_", " ")[:15], fill="black", font=f2)
    dr.line([(xS - GAP // 2, y + 10), (xS - GAP // 2, y + ROWH - 10)], fill="#ddd", width=2); dr.line([(xR - GAP // 2, y + 10), (xR - GAP // 2, y + ROWH - 10)], fill="#ddd", width=2)
    y += ROWH
out = f"{HERE}/tvsd_vs_human_clu_{MONKEY}_{AREA}_{ts}.png"; im.save(out); say("sheet", out)
