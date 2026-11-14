#!/usr/bin/env python3
"""Per category (31.10.2026, Olga: "how do macaques and humans compare on the other categories?"): for each of the 28 readers,
(a) how similarly the two brains ORDER the 1654 concepts along that category: Spearman r between the human consensus score (mean over
20 held-out people) and the monkey IT score (10-fold CV over concepts); (b) how readable the category is in each brain (AUC);
(c) for the most and least agreeing categories, the concepts that the monkey ranks much higher than humans and vice versa.
    ~/muse-venv/bin/python -I tvsd_categories_compare.py"""
import os, glob, time, numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ts = time.strftime("%Y%m%d_%H%M")
newest = lambda pat: sorted(f for f in glob.glob(pat) if not os.path.basename(f).startswith("._"))[-1]
LOG = open(f"{HERE}/tvsd_cat_compare_{ts}.log", "w")
def say(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
H = np.load(newest(f"{HERE}/t1_brain_confusions_*.npz"), allow_pickle=False); cats = list(H["cats"]); tr = list(H["tr_con"]); Y = H["Ytr"].astype(bool)
Zh = H["Ztr"].mean(0); Zh = (Zh - Zh.mean(0)) / Zh.std(0); AUCh = H["AUCtr"].mean(0)
M = {}
for mk in ("monkeyN", "monkeyF"):
    C = np.load(newest(f"{HERE}/tvsd_conf_{mk}_IT_2*.npz"), allow_pickle=False); assert list(C["tr_con"]) == tr and list(C["cats"]) == cats
    Z = C["Zcv"]; M[mk] = ((Z - Z.mean(0)) / Z.std(0), C["AUCc"])
n_in = Y.sum(0)
R = {mk: np.array([spearmanr(Zh[:, j], M[mk][0][:, j]).statistic for j in range(len(cats))]) for mk in M}
Rin = {mk: np.array([spearmanr(Zh[Y[:, j], j], M[mk][0][Y[:, j], j]).statistic if n_in[j] >= 10 else np.nan for j in range(len(cats))]) for mk in M}
Rout = {mk: np.array([spearmanr(Zh[~Y[:, j], j], M[mk][0][~Y[:, j], j]).statistic for j in range(len(cats))]) for mk in M}
rN = R["monkeyN"]; order = np.argsort(-(R["monkeyN"] + R["monkeyF"]) / 2)
say("agreement of the two brains on the ORDER of concepts along each category (Spearman, all 1654 | only the category's own concepts | only the others):")
for j in order: say(f"  {cats[j]:20s} n={n_in[j]:4d}  N {rN[j]:.2f} F {R['monkeyF'][j]:.2f} | own N {Rin['monkeyN'][j]:.2f} F {Rin['monkeyF'][j]:.2f} | others N {Rout['monkeyN'][j]:.2f} F {Rout['monkeyF'][j]:.2f} | AUC human {AUCh[j]:.2f} N {M['monkeyN'][1][j]:.2f} F {M['monkeyF'][1][j]:.2f}")
Zm = (M["monkeyN"][0] + M["monkeyF"][0]) / 2
say("\nwhere they disagree: concepts the MONKEY puts much higher on the category than humans do, and the reverse (difference of z, both monkeys averaged):")
for j in order:
    d = Zm[:, j] - Zh[:, j]; hi = np.argsort(-d)[:6]; lo = np.argsort(d)[:6]
    say(f"  {cats[j]:20s} monkey higher: " + ", ".join(f"{tr[i]} {d[i]:+.1f}" for i in hi) + " | human higher: " + ", ".join(f"{tr[i]} {d[i]:+.1f}" for i in lo))

fig, axs = plt.subplots(1, 2, figsize=(17, 8), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.35))
ax = axs[0]; y = np.arange(len(cats))[::-1]
ax.barh(y + 0.2, rN[order], 0.4, color="#c8393b", label="macaque N, IT"); ax.barh(y - 0.2, R["monkeyF"][order], 0.4, color="#e8a0a0", label="macaque F, IT")
ax.scatter(Rin["monkeyN"][order], y + 0.2, s=14, color="k", zorder=3, label="same, only within the category's own concepts (N)")
ax.set_yticks(y); ax.set_yticklabels([f"{cats[j]} ({n_in[j]})" for j in order], fontsize=8.5); ax.set_xlim(0, 1); ax.set_xlabel("agreement on the order of the 1654 concepts (Spearman r, human EEG vs macaque IT)")
ax.set_title("Do the two brains rank concepts the same way along each category?", loc="left", fontsize=10.5, fontweight="bold"); ax.legend(fontsize=8.5, frameon=False, loc="lower right")
ax = axs[1]; ax.plot([0.5, 1], [0.5, 1], color="#bbb", ls="--", lw=0.8)
ax.scatter(AUCh, M["monkeyN"][1], s=26, color="#c8393b", label="macaque N"); ax.scatter(AUCh, M["monkeyF"][1], s=26, color="#e8a0a0", label="macaque F")
for j in range(len(cats)): ax.annotate(cats[j], (AUCh[j], M["monkeyN"][1][j]), fontsize=7, xytext=(3, 2), textcoords="offset points")
ax.set_xlim(0.5, 1); ax.set_ylim(0.5, 1); ax.set_xlabel("readable in a NEW person's EEG (AUC)"); ax.set_ylabel("readable in the macaque's IT (AUC, new concepts)"); ax.legend(fontsize=8.5, frameon=False, loc="lower right")
ax.set_title("How readable each category is, human vs macaque", loc="left", fontsize=10.5, fontweight="bold")
for a_ in axs:
    for s_ in ("top", "right"): a_.spines[s_].set_visible(False)
fig.suptitle("The 28 category readers in two brains (same THINGS concepts; human = public Alljoined EEG, 20 people; macaque = TVSD IT, Papale et al. 2025)  O. Henry, Oct 2026", fontsize=11)
out = f"{HERE}/tvsd_cat_compare_{ts}.png"; fig.savefig(out, dpi=140, bbox_inches="tight"); say("figure", out)
