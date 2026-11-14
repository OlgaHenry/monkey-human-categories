#!/usr/bin/env python3
"""
Animals step 1b, the comparison (31.10.2026): macaque V1 / V4 / IT category time courses (tvsd_time_course.py) next to the
human posterior-EEG time courses (t1_category_timecourse.py), on one time axis.
  A. AUC(t) for the key categories: human (black, 0-642 ms, mean over 20 held-out people) and monkey areas (0-199 ms);
  B. H8: for each category, the lag that best aligns the human curve to the monkey IT curve (human t = monkey t + lag), and r;
  C. H10: time x time matrix of RDM correlation (monkey area at bin k vs human EEG at window w), and the human whole-window RDM
     (T1-21, 0-642 ms) against the monkey RDM at every bin.

    ~/muse-venv/bin/python -I tvsd_vs_human_tc.py tvsd_tc_monkeyN_<ts>.npz t1_cat_tc_<ts>.npz
"""
import os, sys, time, numpy as np
from scipy.stats import pearsonr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ts = time.strftime("%Y%m%d_%H%M")
Mk = np.load(sys.argv[1], allow_pickle=False); Hu = np.load(sys.argv[2], allow_pickle=False)
monkey = os.path.basename(sys.argv[1]).split("_")[2]
LOG = open(f"{HERE}/tvsd_vs_human_{monkey}_{ts}.log", "w")
def say(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
CATS = list(Mk["cats"]); assert CATS == list(Hu["cats"]); areas = list(Mk["areas"]); tm = Mk["centers"]; th = Hu["wt"]; BASE = list(Mk["base"])
AUCm = {a: Mk[f"{a}_auc"] for a in areas}; Cm = {a: Mk[f"{a}_C"] for a in areas}; AUCh = Hu["AUCp"].mean(1); Ch = Hu["C"]; C_full = Hu["human_C_full"]
iu = np.triu_indices(len(BASE), 1); colA = {"IT": "#c8393b", "V4": "#d9802b", "V1": "#2e6fbd"}
KEY = ["food", "plant", "fruit", "animal", "land animal", "bird", "body part", "clothing", "vehicle", "tool"]

# ---- B. lags (H8): human AUC(t_m + lag) vs monkey IT AUC(t_m) over the monkey bins after onset ----
sel = tm >= 0; lags = np.arange(0, 401, 5); say("H8: best lag of the human curve behind monkey IT (and V1), r over the monkey's 0-199 ms")
LAG = {}
for c in KEY:
    j = CATS.index(c); out = {}
    for a in ("IT", "V1"):
        y = AUCm[a][sel, j]; best = (-9, 0)
        for L in lags:
            x = np.interp(tm[sel] + L, th, AUCh[:, j], left=np.nan, right=np.nan)
            if np.isnan(x).any(): continue
            r = pearsonr(x, y)[0]
            if r > best[0]: best = (r, L)
        out[a] = best
    LAG[c] = out; say(f"  {c:12s} IT: r {out['IT'][0]:.2f} at lag {out['IT'][1]:3d} ms | V1: r {out['V1'][0]:.2f} at lag {out['V1'][1]:3d} ms | "
                      f"peaks: human {th[AUCh[:, j].argmax()]:.0f} ms ({AUCh[:, j].max():.2f}), IT {tm[AUCm['IT'][:, j].argmax()]:.0f} ms ({AUCm['IT'][:, j].max():.2f}), V1 {tm[AUCm['V1'][:, j].argmax()]:.0f} ms ({AUCm['V1'][:, j].max():.2f})")

# ---- C. RDM time x time (H10) ----
TT = {a: np.array([[pearsonr(Cm[a][k][iu], Ch[w][iu])[0] if np.isfinite(Cm[a][k]).all() else np.nan for w in range(len(th))] for k in range(len(tm))]) for a in areas}
Rfull = {a: np.array([pearsonr(Cm[a][k][iu], C_full[iu])[0] if np.isfinite(Cm[a][k]).all() else np.nan for k in range(len(tm))]) for a in areas}
say("\nH10: monkey RDM at each bin vs the human whole-window RDM (T1-21): best bin per area")
for a in areas: k = np.nanargmax(Rfull[a]); say(f"  {a}: r max {Rfull[a][k]:.2f} at {tm[k]:.0f} ms; late window (150-190) mean r {np.nanmean(Rfull[a][(tm > 150) & (tm < 190)]):.2f}; early (70-110) {np.nanmean(Rfull[a][(tm > 70) & (tm < 110)]):.2f}")
for a in areas:
    k, w = np.unravel_index(np.nanargmax(TT[a]), TT[a].shape); say(f"  time x time {a}: best r {TT[a][k, w]:.2f} at monkey {tm[k]:.0f} ms vs human {th[w]:.0f} ms")

# ---- figure ----
fig = plt.figure(figsize=(20, 11)); gs = fig.add_gridspec(3, 5, hspace=0.5, wspace=0.3, left=0.05, right=0.99, top=0.9, bottom=0.06)
for i, c in enumerate(KEY):
    ax = fig.add_subplot(gs[i // 5, i % 5]); j = CATS.index(c)
    ax.plot(th, AUCh[:, j], color="k", lw=2, label="human EEG (new person)")
    for a in areas: ax.plot(tm, AUCm[a][:, j], color=colA[a], lw=1.8, label=f"monkey {a} (new concepts)")
    ax.axhline(0.5, color="#999", ls="--", lw=0.8); ax.axvline(0, color="#999", lw=0.8); ax.set_xlim(-100, 650); ax.set_ylim(0.4, 1.0)
    ax.set_title(f"{c}   (human lags IT by {LAG[c]['IT'][1]} ms, r {LAG[c]['IT'][0]:.2f})", loc="left", fontsize=9.5, fontweight="bold")
    if i % 5 == 0: ax.set_ylabel("AUC")
    if i // 5 == 1: ax.set_xlabel("ms after picture onset")
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    if i == 0: ax.legend(fontsize=7, frameon=False, loc="upper right")
for ai, a in enumerate(areas):
    ax = fig.add_subplot(gs[2, ai]); im = ax.imshow(TT[a], aspect="auto", origin="lower", cmap="RdBu_r", vmin=-0.7, vmax=0.7, extent=[th[0], th[-1], tm[0], tm[-1]])
    ax.set_xlabel("human EEG window, ms"); ax.set_ylabel(f"monkey {a} bin, ms"); ax.set_title(f"{a}: category matrix likeness, time x time", loc="left", fontsize=9.5, fontweight="bold")
plt.colorbar(im, ax=ax, fraction=0.05, pad=0.03).set_label("r between the 26 x 26 category matrices", fontsize=8)
ax = fig.add_subplot(gs[2, 3:5])
for a in areas: ax.plot(tm, Rfull[a], color=colA[a], lw=2, label=f"monkey {a} vs human whole-window RDM (T1-21)")
ax.plot(th, Hu["r_full"], color="k", lw=1.5, ls="--", label="human per-window RDM vs its own whole-window RDM")
ax.axhline(0, color="#999", lw=0.8); ax.axvline(0, color="#999", lw=0.8); ax.set_xlim(-100, 650); ax.set_ylim(-0.2, 1); ax.set_xlabel("ms after picture onset"); ax.legend(fontsize=7.5, frameon=False)
ax.set_title("H10: when is the monkey's category matrix most like the human one?", loc="left", fontsize=9.5, fontweight="bold")
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.suptitle(f"The same THINGS categories over time: human posterior EEG (Alljoined, 20 people, ~33 ms windows) and macaque V1 / V4 / IT (TVSD {monkey}, 30 ms windows, recording ends at 199 ms);  O. Henry, Oct 2026", fontsize=11)
out = f"{HERE}/tvsd_vs_human_{monkey}_{ts}.png"; fig.savefig(out, dpi=140, bbox_inches="tight"); say("figure", out)
