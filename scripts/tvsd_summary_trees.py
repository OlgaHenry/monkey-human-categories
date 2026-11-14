#!/usr/bin/env python3
"""
Animals, the one summary picture Olga asked for (31.10.2026): the averaged macaque matrix next to the human one; the category TREES
of both brains with colour for what agrees and what moves; the small "letters" (top branches) of each brain; and picture examples
of what each brain lets into a category (beards vs rocking horses).
Human: T1-21 (26 THINGS categories, posterior EEG, 20 people). Macaque: mean of monkeys N and F, IT, authors' window (tvsd_categories.py).
Trees: average linkage on 1 - r, cut into 3 branches; macaque branches matched to human branches by overlap; a category drawn in its
human branch colour if it stays, in orange if it moves to another branch in the macaque.
    ~/muse-venv/bin/python -I tvsd_summary_trees.py
"""
import os, glob, time, textwrap, numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr
from PIL import Image, ImageDraw, ImageFont
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ts = time.strftime("%Y%m%d_%H%M"); IMG = "/Volumes/Traveling/eeg2026/track1/images/train/training_images"
newest = lambda pat: sorted(f for f in glob.glob(pat) if not os.path.basename(f).startswith("._"))[-1]
LOG = open(f"{HERE}/tvsd_summary_trees_{ts}.log", "w")
def say(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
Hm = np.load(f"{HERE}/t1_brain_categories_20261029_2145.npz", allow_pickle=False); BASE = list(Hm["base"]); Ch = Hm["C"]; Lh = Hm["Lk"]
MN = np.load(newest(f"{HERE}/tvsd_cat_monkeyN_*.npz"), allow_pickle=False); MF = np.load(newest(f"{HERE}/tvsd_cat_monkeyF_*.npz"), allow_pickle=False)
Cm = (MN["IT_C"] + MF["IT_C"]) / 2; n = len(BASE); iu = np.triu_indices(n, 1)
Dm = 1 - Cm; np.fill_diagonal(Dm, 0); Dm = (Dm + Dm.T) / 2; Lm = linkage(squareform(Dm, checks=False), "average")
say(f"human vs macaque mean matrix: r = {pearsonr(Ch[iu], Cm[iu])[0]:.2f}  (N {pearsonr(Ch[iu], MN['IT_C'][iu])[0]:.2f}, F {pearsonr(Ch[iu], MF['IT_C'][iu])[0]:.2f})")
K = 3; ch_ = fcluster(Lh, K, "maxclust"); cm_ = fcluster(Lm, K, "maxclust")
CT = np.array([[int(((cm_ == i) & (ch_ == j)).sum()) for j in range(1, K + 1)] for i in range(1, K + 1)]); ri, cj = linear_sum_assignment(-CT)
match = {int(i) + 1: int(j) + 1 for i, j in zip(ri, cj)}                       # macaque cluster -> human cluster
cm_h = np.array([match[c] for c in cm_]); moved = cm_h != ch_
def name_of(members):
    nat = {"animal", "bird", "food", "fruit", "vegetable", "dessert", "drink", "plant"}; body = {"body part", "clothing", "clothing accessory", "toy"}
    a, b = sum(m in nat for m in members), sum(m in body for m in members); c = len(members) - a - b
    parts = [];
    if a: parts.append(f"natural {a}")
    if b: parts.append(f"human body {b}")
    if c: parts.append(f"man-made {c}")
    return ", ".join(parts)
PAL = {1: "#2a7a2a", 2: "#a03030", 3: "#444444"}
# make human cluster ids follow the natural / body / man-made meaning for colours
means = {}
for j in range(1, K + 1):
    mem = [BASE[i] for i in range(n) if ch_[i] == j]; means[j] = mem
order_ids = sorted(range(1, K + 1), key=lambda j: (-sum(m in {"animal", "bird", "food", "fruit", "vegetable", "dessert", "drink", "plant"} for m in means[j]) / len(means[j]),
                                                   -sum(m in {"body part", "clothing", "clothing accessory", "toy"} for m in means[j]) / len(means[j])))
remap = {old: new for new, old in enumerate(order_ids, 1)}; ch_ = np.array([remap[c] for c in ch_]); cm_h = np.array([remap[c] for c in cm_h])
say("human branches (k=3):"); [say(f"  branch {j} [{name_of([BASE[i] for i in range(n) if ch_[i] == j])}]: " + ", ".join(BASE[i] for i in range(n) if ch_[i] == j)) for j in range(1, K + 1)]
say("macaque branches (k=3, matched):"); [say(f"  branch {j} [{name_of([BASE[i] for i in range(n) if cm_h[i] == j])}]: " + ", ".join(BASE[i] for i in range(n) if cm_h[i] == j)) for j in range(1, K + 1)]
say("categories that change branch in the macaque: " + ", ".join(f"{BASE[i]} (human {ch_[i]} -> macaque {cm_h[i]})" for i in range(n) if moved[i]))
# the macaque's own finer split of the natural branch (k=4 / 5) for the text
for k in (4, 5):
    cmk = fcluster(Lm, k, "maxclust"); say(f"macaque k={k}: " + " | ".join(", ".join(BASE[i] for i in range(n) if cmk[i] == j) for j in range(1, k + 1)))
    chk = fcluster(Lh, k, "maxclust"); say(f"human   k={k}: " + " | ".join(", ".join(BASE[i] for i in range(n) if chk[i] == j) for j in range(1, k + 1)))

# ---- figure ----
fig = plt.figure(figsize=(22, 26)); gs = fig.add_gridspec(4, 2, height_ratios=[1.15, 0.8, 0.42, 1.5], hspace=0.32, wspace=0.25, left=0.08, right=0.98, top=0.95, bottom=0.02)
dh = dendrogram(Lh, no_plot=True); leaves = dh["leaves"]; names = [BASE[i] for i in leaves]
for col_, (ttl, C) in enumerate((("Human posterior EEG (20 people, 0-642 ms)", Ch), (f"Macaque IT, average of monkeys N and F (75-175 ms);  r with human {pearsonr(Ch[iu], Cm[iu])[0]:.2f}", Cm))):
    ax = fig.add_subplot(gs[0, col_]); M = C[np.ix_(leaves, leaves)].copy(); np.fill_diagonal(M, np.nan)
    im = ax.imshow(M, cmap="RdBu_r", vmin=-0.8, vmax=0.8); ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.set_xticklabels(names, rotation=90, fontsize=9); ax.set_yticklabels(names, fontsize=9)
    for lab, i in zip(ax.get_xticklabels(), leaves): lab.set_color(PAL[ch_[i]])
    for lab, i in zip(ax.get_yticklabels(), leaves): lab.set_color(PAL[ch_[i]])
    ax.set_title(ttl, loc="left", fontsize=12, fontweight="bold")
cb = fig.colorbar(im, ax=fig.axes, fraction=0.01, pad=0.01, shrink=0.5, anchor=(0, 1)); cb.set_label("how alike the two categories' brain patterns are (r)")
def leafset(L, node, n):
    if node < n: return {node}
    a, b = int(L[node - n, 0]), int(L[node - n, 1]); return leafset(L, a, n) | leafset(L, b, n)
def draw_tree(ax, L, cl, title, mark_moved):
    def lcf(node):
        s = leafset(L, node, n); cs = {cl[i] for i in s}; return PAL[cs.pop()] if len(cs) == 1 else "#aaaaaa"
    d = dendrogram(L, ax=ax, labels=BASE, link_color_func=lcf, leaf_rotation=90, leaf_font_size=10)
    for lab in ax.get_xticklabels():
        i = BASE.index(lab.get_text()); lab.set_color(PAL[cl[i]])
        if mark_moved and moved[i]: lab.set_bbox(dict(facecolor="#ffb347", edgecolor="none", alpha=0.7, pad=1.5)); lab.set_fontweight("bold")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold"); ax.set_ylabel("distance (1 - r)")
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
draw_tree(fig.add_subplot(gs[1, 0]), Lh, ch_, "Human tree of the 26 categories (3 branches: green natural, red human body, grey man-made)", False)
draw_tree(fig.add_subplot(gs[1, 1]), Lm, cm_h, "Macaque tree (same colours = the matched branch; orange box = the category sits in a different branch than in us)", True)
# letters
for col_, (cl, who) in enumerate(((ch_, "human"), (cm_h, "macaque"))):
    ax = fig.add_subplot(gs[2, col_]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for j in range(1, K + 1):
        mem = [BASE[i] for i in range(n) if cl[i] == j]; x0 = (j - 1) / K
        ax.add_patch(plt.Rectangle((x0 + 0.005, 0.05), 1 / K - 0.01, 0.9, facecolor=PAL[j], alpha=0.12, edgecolor=PAL[j], lw=2))
        ax.text(x0 + 0.015, 0.9, textwrap.fill(f"{who} letter {j}: {name_of(mem)}", 34), fontsize=10, fontweight="bold", color=PAL[j], va="top")
        ax.text(x0 + 0.015, 0.62, textwrap.fill(", ".join(mem), 40), fontsize=8.5, va="top", color="#222", linespacing=1.25)
    ax.set_title(f"The {who}'s three big letters (top branches of the tree)", loc="left", fontsize=11, fontweight="bold")
# examples
tr = list(np.load(newest(f"{HERE}/t1_brain_confusions_*.npz"), allow_pickle=False)["tr_con"])
EX = [("animal", "DIFFERENT: we let in face and fur, the macaque a body with a head", ["beard", "mustache", "skull", "wig"], ["racehorse", "rocking_horse", "gargoyle", "teddy_bear"]),
      ("fruit", "DIFFERENT: we let in small bright bits, the macaque round things", ["paperclip", "bead", "graffiti", "cornucopia"], ["balloon", "tennis_ball", "bowling_ball", "bubble"]),
      ("plant", "SAME: both let in dry fibrous texture", ["straw1", "hay", "tinsel", "bark"], ["mulch", "wreath", "beehive", "pine_needle"]),
      ("clothing", "SAME: both read empty clothing and a torso as one thing", ["chest1", "torso", "hairnet", "tongue"], ["sling", "torso", "chest1", "mannequin"])]
f1 = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 26); f2 = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
def thumb(name, size):
    i = tr.index(name); folder = f"{IMG}/{i + 1:05d}_{name}"; f = sorted(x for x in os.listdir(folder) if x.lower().endswith(".jpg") and not x.startswith("._"))[0]
    im = Image.open(f"{folder}/{f}").convert("RGB"); im.thumbnail((size, size)); bg = Image.new("RGB", (size, size), "white"); bg.paste(im, ((size - im.width) // 2, (size - im.height) // 2)); return bg
T_ = 150; ROW = T_ + 70; W = 8 * T_ + 160; canvas = Image.new("RGB", (W, len(EX) * ROW + 10), "white"); dr = ImageDraw.Draw(canvas)
for r, (cat, note, hum, mon) in enumerate(EX):
    y = r * ROW + 8; dr.text((10, y), f"'{cat}' reader, the foreign concepts it lets in.", fill="#222", font=f1); dr.text((620, y + 4), note, fill="#555", font=f2)
    dr.text((10, y + 34), "human EEG", fill="#2b4ca3", font=f2); dr.text((4 * T_ + 130, y + 34), "macaque IT", fill="#a03030", font=f2)
    for j, nm_ in enumerate(hum): canvas.paste(thumb(nm_, T_ - 6), (10 + j * T_, y + 58)); dr.text((10 + j * T_, y + 58 + T_ - 24), nm_.replace("_", " "), fill="black", font=f2)
    for j, nm_ in enumerate(mon): canvas.paste(thumb(nm_, T_ - 6), (4 * T_ + 130 + j * T_, y + 58)); dr.text((4 * T_ + 130 + j * T_, y + 58 + T_ - 24), nm_.replace("_", " "), fill="black", font=f2)
    dr.line([(4 * T_ + 70, y + 30), (4 * T_ + 70, y + ROW - 10)], fill="#ccc", width=3)
ax = fig.add_subplot(gs[3, :]); ax.imshow(canvas); ax.axis("off"); ax.set_title("What each brain lets into a category (top intruders from the confusion sheets, T1-25 and step 1)", loc="left", fontsize=12, fontweight="bold")
fig.suptitle("The same 26 THINGS categories in a human and in a macaque brain: matrices, trees, letters, and what gets let in.  O. Henry, Oct 2026", fontsize=14, y=0.985)
out = f"{HERE}/tvsd_summary_trees_{ts}.png"; fig.savefig(out, dpi=110, bbox_inches="tight"); say("figure", out)
