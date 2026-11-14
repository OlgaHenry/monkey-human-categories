#!/usr/bin/env python3
"""
Animals step 1c (31.10.2026): the second macaque (F) as a replication of the first (N), from tvsd_categories.py outputs.
  A. per area: r between the two monkeys' 26 x 26 category matrices, next to each monkey's r with the human EEG matrix (T1-21);
  B. per area: readability (AUC, 10-fold CV over concepts) of every category in F against N, with the human value for scale;
  C. the IT intruder / deserter lists from the two picture logs (t1_brain_confusions_pics.py), overlap of the top 6 per reader,
     and the 'animal' reader medians for birds, insects, water animals (and the snakes) in both monkeys.
    ~/muse-venv/bin/python -I tvsd_F_vs_N.py [pics log monkeyN IT] [pics log monkeyF IT]
"""
import os, sys, re, glob, time, numpy as np
from scipy.stats import pearsonr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ts = time.strftime("%Y%m%d_%H%M")
newest = lambda pat: sorted(f for f in glob.glob(pat) if not os.path.basename(f).startswith("._"))[-1]
LOG = open(f"{HERE}/tvsd_F_vs_N_{ts}.log", "w")
def say(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
N = np.load(newest(f"{HERE}/tvsd_cat_monkeyN_*.npz"), allow_pickle=False); F = np.load(newest(f"{HERE}/tvsd_cat_monkeyF_*.npz"), allow_pickle=False)
cats = list(N["cats"]); assert cats == list(F["cats"]); areas = ["V1", "V4", "IT"]; Ch = N["human_C"]; iu = np.triu_indices(Ch.shape[0], 1)
hum = N["human_auc"]; col = {"V1": "#2e6fbd", "V4": "#d9802b", "IT": "#c8393b"}

say("A. category matrices (26 x 26): F vs N, and each vs the human EEG matrix")
R = {}
for a in areas:
    r_fn = pearsonr(F[f"{a}_C"][iu], N[f"{a}_C"][iu])[0]; r_fh = pearsonr(F[f"{a}_C"][iu], Ch[iu])[0]; r_nh = pearsonr(N[f"{a}_C"][iu], Ch[iu])[0]
    R[a] = (r_fn, r_fh, r_nh); say(f"  {a}: F vs N r = {r_fn:.2f}   F vs human {r_fh:.2f}   N vs human {r_nh:.2f}   (split-half F {float(F[f'{a}_r_half']):.2f}, N {float(N[f'{a}_r_half']):.2f})")
say("\nB. readability (AUC cv) F vs N per area; categories where |F - N| >= 0.05:")
for a in areas:
    d = F[f"{a}_auc"] - N[f"{a}_auc"]; r = pearsonr(F[f"{a}_auc"], N[f"{a}_auc"])[0]
    say(f"  {a}: r over 28 categories {r:.2f}, mean F - N {d.mean():+.3f}; " + ", ".join(f"{cats[j]} {N[f'{a}_auc'][j]:.2f}->{F[f'{a}_auc'][j]:.2f}" for j in np.argsort(-np.abs(d)) if abs(d[j]) >= 0.05))
for c in ("bird", "animal", "land animal", "body part", "food", "plant", "clothing", "water animal"):
    j = cats.index(c); say(f"    {c:12s} " + "  ".join(f"{a} N {N[f'{a}_auc'][j]:.2f} F {F[f'{a}_auc'][j]:.2f}" for a in areas) + f"  human {hum[j]:.2f}")

# ---- C. logs of the picture sheets ----
def parse(path):
    txt = open(path).read(); out = {"A": {}, "B": {}}
    for m in re.finditer(r"^  (birds|land animals|water animals|insects) n=(\d+) median ([+-][\d.]+): (.*)$", txt, re.M):
        out["A"][m.group(1)] = (float(m.group(3)), re.findall(r"#\d+ (\S+) ([+-][\d.]+)", m.group(4)))
    cur = None
    for line in txt.splitlines():
        m = re.match(r"^B\. (\S+): deserters \| intruders", line)
        if m: cur = m.group(1); continue
        if cur and re.match(r"^  \S", line):
            m = re.match(r"^  (.+?)\s+out: (.*?)\s+\|\s+in: (.*)$", line)
            if m: out["B"][m.group(1).strip()] = (re.findall(r"#\d+ (\S+)", m.group(2)), re.findall(r"#\d+ (\S+)", m.group(3)))
    return out
logs = sys.argv[1:3] if len(sys.argv) >= 3 else [newest(f"{HERE}/tvsd_monkeyN_IT_2*.log"), newest(f"{HERE}/tvsd_monkeyF_IT_*.log")]
PN, PF = parse(logs[0]), parse(logs[1]); say(f"\nC. picture logs: {os.path.basename(logs[0])}  |  {os.path.basename(logs[1])}")
say("  'animal' reader, median z per group (N | F):")
for g in ("land animals", "birds", "insects", "water animals"):
    if g in PN["A"] and g in PF["A"]: say(f"    {g:14s} N {PN['A'][g][0]:+.2f}  F {PF['A'][g][0]:+.2f}")
for g in ("water animals",):
    for nm_, lab in (("snake", "snake"), ("rattlesnake", "rattlesnake")):
        zn = dict(PN["A"].get(g, (0, []))[1]).get(nm_); zf = dict(PF["A"].get(g, (0, []))[1]).get(nm_); say(f"    {lab:14s} N {zn}  F {zf}")
say("  top 6 intruders / deserters per IT reader, overlap F with N:")
OV = {}
for rd in PN["B"]:
    if rd not in PF["B"]: continue
    dn, inn = PN["B"][rd]; df, inf = PF["B"][rd]; oi = [x for x in inf[:6] if x in inn[:6]]; od = [x for x in df[:6] if x in dn[:6]]
    OV[rd] = (len(oi), len(od)); say(f"    {rd:14s} intruders N: {', '.join(inn[:6])} | F: {', '.join(inf[:6])}  -> {len(oi)} shared ({', '.join(oi)})")
    say(f"    {'':14s} deserters N: {', '.join(dn[:6])} | F: {', '.join(df[:6])}  -> {len(od)} shared")

# ---- figure ----
fig, axs = plt.subplots(1, 4, figsize=(21, 5.2), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.9], wspace=0.3))
for k, a in enumerate(areas):
    ax = axs[k]; x = N[f"{a}_auc"]; y = F[f"{a}_auc"]
    ax.plot([0.4, 1], [0.4, 1], color="#999", lw=0.8, ls="--"); ax.scatter(x, y, s=28, color=col[a], zorder=3)
    for j, c in enumerate(cats):
        if abs(y[j] - x[j]) >= 0.05 or c in ("bird", "animal", "body part", "food", "clothing", "insect"): ax.annotate(c, (x[j], y[j]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlim(0.4, 1.0); ax.set_ylim(0.4, 1.0); ax.set_xlabel("monkey N, AUC"); ax.set_ylabel("monkey F, AUC")
    ax.set_title(f"{a}: readability of the 28 categories, F vs N (r {pearsonr(x, y)[0]:.2f})", loc="left", fontsize=9.5, fontweight="bold")
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax = axs[3]; w = 0.26; xs = np.arange(3)
for i, (lab, hatch) in enumerate((("F vs N", ""), ("F vs human EEG", "//"), ("N vs human EEG", "..."))):
    ax.bar(xs + (i - 1) * w, [R[a][i] for a in areas], w, color=[col[a] for a in areas], alpha=(1.0, 0.6, 0.35)[i], hatch=hatch, edgecolor="white", label=lab)
ax.set_xticks(xs); ax.set_xticklabels(areas); ax.set_ylim(0, 1); ax.set_ylabel("r between 26 x 26 category matrices"); ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_title("Category matrices: the two monkeys vs each other and vs humans", loc="left", fontsize=9.5, fontweight="bold")
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.suptitle("The same THINGS categories in two macaques (TVSD N and F, one window per area, 10-fold CV over concepts) and in human posterior EEG (T1-21);  O. Henry, Oct 2026", fontsize=10.5)
out = f"{HERE}/tvsd_F_vs_N_{ts}.png"; fig.savefig(out, dpi=140, bbox_inches="tight"); say("figure", out)
