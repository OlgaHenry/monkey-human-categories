#!/usr/bin/env python3
"""
Animals (31.10.2026, Olga: "and the other groups? the heat matrix looked very similar"): the 26 x 26 category matrices side by side,
macaque IT (N and F) and human posterior EEG (T1-21), in ONE order of categories (the human dendrogram order from T1-21's linkage),
plus where the two brains disagree most: the category pairs whose similarity differs most between monkey IT (mean of N and F) and human.
Matrices = Pearson correlation between the mean reader-score patterns of two categories (as in T1-21 and tvsd_categories.py).
    ~/muse-venv/bin/python -I tvsd_matrices_side_by_side.py
"""
import os, glob, time, numpy as np
from scipy.cluster.hierarchy import leaves_list
from scipy.stats import pearsonr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ts = time.strftime("%Y%m%d_%H%M")
newest = lambda pat: sorted(f for f in glob.glob(pat) if not os.path.basename(f).startswith("._"))[-1]
LOG = open(f"{HERE}/tvsd_matrices_{ts}.log", "w")
def say(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
Hm = np.load(f"{HERE}/t1_brain_categories_20261029_2145.npz", allow_pickle=False); BASE = list(Hm["base"]); Ch = Hm["C"]; leaves = leaves_list(Hm["Lk"])
MN = np.load(newest(f"{HERE}/tvsd_cat_monkeyN_*.npz"), allow_pickle=False); MF = np.load(newest(f"{HERE}/tvsd_cat_monkeyF_*.npz"), allow_pickle=False)
KUST = {"natural": ["animal", "bird", "food", "fruit", "vegetable", "dessert", "drink", "plant"], "human body": ["body part", "clothing", "clothing accessory", "toy"]}
kcol = {c: ("#2a7a2a" if c in KUST["natural"] else "#a03030" if c in KUST["human body"] else "#444") for c in BASE}
iu = np.triu_indices(26, 1); order = leaves; names = [BASE[i] for i in order]
mats = [("human posterior EEG (20 people, 0-642 ms)", Ch), ("macaque N, IT (75-175 ms)", MN["IT_C"]), ("macaque F, IT (75-175 ms)", MF["IT_C"]), ("macaque N, V1 (25-125 ms)", MN["V1_C"])]
for t, C in mats[1:]: say(f"{t} vs human: r = {pearsonr(C[iu], Ch[iu])[0]:.2f}")
say(f"N IT vs F IT: r = {pearsonr(MN['IT_C'][iu], MF['IT_C'][iu])[0]:.2f}")
Cm = (MN["IT_C"] + MF["IT_C"]) / 2; Dif = Cm - Ch
pairs = sorted(((Dif[i, j], BASE[i], BASE[j]) for i, j in zip(*iu)), key=lambda x: x[0])
say("\npairs closer in the MONKEY than in humans (monkey r - human r):"); [say(f"  {a} ~ {b}: {d:+.2f} (monkey {Cm[BASE.index(a), BASE.index(b)]:+.2f}, human {Ch[BASE.index(a), BASE.index(b)]:+.2f})") for d, a, b in pairs[::-1][:12]]
say("pairs closer in HUMANS than in the monkey:"); [say(f"  {a} ~ {b}: {d:+.2f} (monkey {Cm[BASE.index(a), BASE.index(b)]:+.2f}, human {Ch[BASE.index(a), BASE.index(b)]:+.2f})") for d, a, b in pairs[:12]]
# nearest neighbour of each category in each brain
say("\nnearest category (highest correlation) per category: human | monkey N IT | monkey F IT")
for i, c in enumerate(BASE):
    nn = []
    for C in (Ch, MN["IT_C"], MF["IT_C"]): r = C[i].copy(); r[i] = -9; j = int(np.argmax(r)); nn.append(f"{BASE[j]} {r[j]:+.2f}")
    say(f"  {c:20s} " + " | ".join(nn))

fig = plt.figure(figsize=(22, 11.5)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.35, wspace=0.42, left=0.07, right=0.99, top=0.9, bottom=0.05)
pos = [(0, 0), (0, 1), (1, 1), (1, 0)]
for (t, C), (r_, c_) in zip(mats, pos):
    ax = fig.add_subplot(gs[r_, c_]); M = C[np.ix_(order, order)].copy(); np.fill_diagonal(M, np.nan)
    im = ax.imshow(M, cmap="RdBu_r", vmin=-0.8, vmax=0.8); ax.set_xticks(range(26)); ax.set_yticks(range(26))
    ax.set_xticklabels(names, rotation=90, fontsize=7.5); ax.set_yticklabels(names, fontsize=7.5)
    for lab, nm_ in zip(ax.get_xticklabels() + ax.get_yticklabels(), names + names): lab.set_color(kcol[nm_])
    rr = "" if C is Ch else f"   r with human = {pearsonr(C[iu], Ch[iu])[0]:.2f}"; ax.set_title(t + rr, loc="left", fontsize=10, fontweight="bold")
cb = fig.colorbar(im, ax=fig.axes, fraction=0.012, pad=0.01); cb.set_label("similarity of the two categories' brain patterns (r)")
ax = fig.add_subplot(gs[:, 2]); x = Ch[iu]; y = Cm[iu]; ax.scatter(x, y, s=10, color="#999", alpha=0.6)
ax.plot([-0.8, 1], [-0.8, 1], color="#bbb", lw=0.8, ls="--"); ax.set_xlabel("similarity in human EEG"); ax.set_ylabel("similarity in macaque IT (mean of N and F)")
ax.set_title(f"Every pair of categories: human vs macaque (r = {pearsonr(x, y)[0]:.2f}); labelled = the 8 + 8 largest disagreements", loc="left", fontsize=10, fontweight="bold")
for d, a, b in pairs[:8] + pairs[::-1][:8]:
    i, j = BASE.index(a), BASE.index(b); ax.scatter(Ch[i, j], Cm[i, j], s=22, color="#c8393b" if d > 0 else "#2e6fbd"); ax.annotate(f"{a} ~ {b}", (Ch[i, j], Cm[i, j]), fontsize=7.5, xytext=(4, 2), textcoords="offset points", color="#c8393b" if d > 0 else "#2e6fbd")
ax.text(0.02, 0.97, "red: closer in the monkey than in us\nblue: closer in us than in the monkey", transform=ax.transAxes, va="top", fontsize=9)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.suptitle("The 26 THINGS categories, how alike their brain patterns are: human posterior EEG next to macaque IT and V1, one category order (human T1-21 tree); green = natural, red = human body, grey = man-made.  O. Henry, Oct 2026", fontsize=11)
out = f"{HERE}/tvsd_matrices_{ts}.png"; fig.savefig(out, dpi=130, bbox_inches="tight"); say("figure", out)
