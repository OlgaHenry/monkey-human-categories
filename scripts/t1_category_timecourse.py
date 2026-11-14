#!/usr/bin/env python3
"""
Animals step 1b, human side (31.10.2026): the T1-21 category readers (28 categories, shrinkage LDA one-vs-rest, 17 posterior
channels) in a SLIDING window over the ERP of a new person, leave-one-person-out across the 20 Alljoined people, so that the
time course of each category in human EEG can be laid next to the macaque's V1 / V4 / IT time courses (tvsd_time_course.py).
Window = 4 samples (~33 ms) every sample (~8 ms), 0-642 ms; alpha fixed at 0.3 (no inner pick, to keep it cheap).
Also: the category RDM (26 base categories) of the human consensus per window, for the time x time comparison with the monkey.

    OMP_NUM_THREADS=2 nice -n 10 ~/anaconda3/bin/python3 t1_category_timecourse.py        (T1_QUICK=4 for a dry run)
Outputs: t1_cat_tc_<ts>.{log,npz,png} in ~/track1-olga.
"""
import os, sys, glob, csv, time
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr, pearsonr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

TR = "/Volumes/Traveling/eeg2026/track1"; HERE = os.path.dirname(os.path.abspath(__file__)); ts = time.strftime("%Y%m%d_%H%M")
QUICK = int(os.environ.get("T1_QUICK", "0")); t_start = time.time()
OUTD = os.environ.get("T1_SCRATCH", HERE) if QUICK else HERE
LOG = open(f"{OUTD}/t1_cat_tc_{ts}.log", "w")
def say(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def newest(pat): fs = [f for f in sorted(glob.glob(pat)) if not os.path.basename(f).startswith("._")]; return fs[-1]
POST = ["P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2"]
subs = [f"{i:02d}" for i in range(1, 21)][:QUICK or 20]; nsub = len(subs); ALPHA = 0.3; WL = 4

# ---- concepts and categories (same as T1-21 / T1-25) ----
CL = np.load(newest(f"{TR}/t1_concept_letters_*.npz"), allow_pickle=False)
tr_con = list(CL["concept"][:16540][::10]); ntr = len(tr_con); assert ntr == 1654
R = {r["uniqueID"]: r for r in csv.DictReader(open("/Volumes/Traveling/mac-backup/muse-lab/things_eeg1/concepts.tsv"), delimiter="\t")}
def split(x): return {s.strip() for s in x.split(",") if s.strip()}
top = {u: split(R[u]["Top-down Category (manual selection)"]) for u in R}; bot = {u: split(R[u]["All Bottom-up Categories"]) for u in R}
WATER = {"fish", "sea animal", "reptile", "amphibian", "sea creature", "shellfish", "crustacean", "mollusk", "aquatic animal", "sea life",
         "saltwater fish", "sea mammal", "snake", "worm", "larva", "spider", "invertebrate"}
HB = np.load(f"{HERE}/t1_brain_categories_20261029_2145.npz", allow_pickle=False); BASE = list(HB["base"]); C_h = HB["C"]
def flags(u):
    f = {c: (c in top[u]) for c in BASE}
    f["land animal"] = ("animal" in top[u]) and not ("bird" in top[u]) and not ("insect" in top[u]) and not (bot[u] & WATER)
    f["water animal"] = ("animal" in top[u]) and not ("bird" in top[u]) and not ("insect" in top[u]) and bool(bot[u] & WATER)
    return f
CATS = BASE + ["land animal", "water animal"]; nC = len(CATS)
Ytr = np.column_stack([[flags(u)[c] for u in tr_con] for c in CATS]).astype(np.float64)

# ---- features: per-concept ERP, 17 channels, scaled per person as in T1-21 ----
d0 = np.load(newest(f"{TR}/erp/t1_erpc_sub-01_*.npz"), allow_pickle=False); t = d0["times"]; W0, W1 = 24, 102; tau = np.arange(W0, W1); nt = len(tau); nch = len(POST)
def feats(X, ch_list):
    idx = [list(ch_list).index(c) for c in POST]; return X[:, idx][:, :, tau].astype(np.float64)        # (concepts, 17, nt)
FZ = {}
for o, sub in enumerate(subs):
    e = np.load(newest(f"{TR}/erp/t1_erpc_sub-{sub}_*.npz"), allow_pickle=False); F = feats(e["half"].mean(0), e["ch"])
    m = F.mean(0, keepdims=True); sd = np.sqrt(((F - m) ** 2).mean(0)).mean(1, keepdims=True)              # per channel scale
    FZ[o] = ((F - m) / sd[None]).astype(np.float32); del e, F
    say(f"loaded sub-{sub}  [{time.time() - t_start:.0f} s]")
wins = [(i, i + WL) for i in range(0, nt - WL + 1)]; nw = len(wins); wt = np.array([t[tau[a:b]].mean() * 1000 for a, b in wins])
say(f"{nw} windows of {WL} samples ({(t[tau[WL - 1]] - t[tau[0]]) * 1000:.0f} ms), centres {wt[0]:.0f}-{wt[-1]:.0f} ms; p = {nch * WL}")

# ---- LOPO readers per window ----
def readers(S, s1, s11, n):
    n1 = Ytr.sum(0) * (n / ntr); out = []
    for j in range(nC):
        mu1 = s11[j] / n1[j]; mu0 = (s1 - s11[j]) / (n - n1[j])
        Sw = (S - n1[j] * np.outer(mu1, mu1) - (n - n1[j]) * np.outer(mu0, mu0)) / (n - 2)
        lam, V = np.linalg.eigh(Sw); lam = np.maximum(lam, 0); tr = lam.mean(); Vd = V.T @ (mu1 - mu0)
        w = V @ (Vd / ((1 - ALPHA) * lam + ALPHA * tr)); w /= np.sqrt(w @ (S / n) @ w); out.append(w)
    return out
Z = np.zeros((nw, nsub, ntr, nC), np.float32); AUCp = np.zeros((nw, nsub, nC)); Cw = np.zeros((nw, len(BASE), len(BASE))); iu = np.triu_indices(len(BASE), 1)
for wi, (a, b) in enumerate(wins):
    X = {o: FZ[o][:, :, a:b].reshape(ntr, -1).astype(np.float64) for o in range(nsub)}
    G = {o: (X[o].T @ X[o], X[o].sum(0), Ytr.T @ X[o]) for o in range(nsub)}
    for s in range(nsub):
        O = [o for o in range(nsub) if o != s]
        S = sum(G[o][0] for o in O); s1 = sum(G[o][1] for o in O); s11 = sum(G[o][2] for o in O)
        W = np.column_stack(readers(S, s1, s11, ntr * len(O))); Z[wi, s] = X[s] @ W
        AUCp[wi, s] = [roc_auc_score(Ytr[:, j], Z[wi, s, :, j]) for j in range(nC)]
    Xm = sum(X[o] for o in range(nsub)) / nsub; Gc = np.array([Xm[Ytr[:, j] > 0].mean(0) for j in range(len(BASE))]); Gc -= Gc.mean(0); Cw[wi] = np.corrcoef(Gc)
    if wi % 10 == 0: say(f"  window {wt[wi]:4.0f} ms: " + " ".join(f"{c.split()[0][:5]} {AUCp[wi, :, j].mean():.2f}" for j, c in enumerate(CATS) if c in ("animal", "bird", "body part", "food", "plant", "clothing", "vehicle", "tool")) + f"  [{time.time() - t_start:.0f} s]")
Zc = Z.mean(1); AUCc = np.array([[roc_auc_score(Ytr[:, j], Zc[wi, :, j]) for j in range(nC)] for wi in range(nw)])
A_, B_ = Z[:, 0::2].mean(1), Z[:, 1::2].mean(1); rel = np.array([[spearmanr(A_[wi, :, j], B_[wi, :, j])[0] for j in range(nC)] for wi in range(nw)])
r_full = np.array([pearsonr(Cw[wi][iu], C_h[iu])[0] for wi in range(nw)])
say("\npeak of the consensus AUC per category (window centre, ms):")
for j in np.argsort(-AUCc.max(0)): say(f"  {CATS[j]:20s} peak {AUCc[:, j].max():.3f} at {wt[AUCc[:, j].argmax()]:4.0f} ms; per-person peak {AUCp[:, :, j].mean(1).max():.3f}")
np.savez(f"{OUTD}/t1_cat_tc_{ts}.npz", cats=np.array(CATS), base=np.array(BASE), subs=np.array(subs), tr_con=np.array(tr_con), Ytr=Ytr.astype(np.int8), wt=wt,
         AUCp=AUCp, AUCc=AUCc, rel=rel, Zc=Zc, C=Cw, r_full=r_full, human_C_full=C_h,
         note=f"T1-21 readers in a sliding {WL}-sample (~{(t[tau[WL - 1]] - t[tau[0]]) * 1000:.0f} ms) window, LOPO over {nsub} people, alpha {ALPHA}; Zc = mean over held-out people")
# figure
SHOW = ["food", "plant", "vegetable", "fruit", "animal", "land animal", "bird", "insect", "body part", "clothing", "vehicle", "tool", "electronic device", "furniture"]
SHOW = [c for c in SHOW if c in CATS]; cmap = plt.get_cmap("tab20"); col = {c: cmap(i) for i, c in enumerate(SHOW)}
fig, axs = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw=dict(width_ratios=[1.4, 1], wspace=0.25))
ax = axs[0]
for c in SHOW: ax.plot(wt, AUCp[:, :, CATS.index(c)].mean(1), color=col[c], lw=2 if c in ("animal", "food", "body part", "bird") else 1.2, label=c)
ax.axhline(0.5, color="#999", ls="--", lw=0.8); ax.set_ylim(0.4, 1.0); ax.set_xlim(wt[0], wt[-1]); ax.set_xlabel("time after picture onset, ms"); ax.set_ylabel("AUC in a new person (mean of 20)")
ax.set_title("Human posterior EEG: when each category becomes readable", loc="left", fontweight="bold"); ax.legend(fontsize=7.5, ncol=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14))
ax = axs[1]; ax.plot(wt, r_full, color="k", lw=2); ax.axhline(0, color="#999", lw=0.8); ax.set_ylim(-0.2, 1); ax.set_xlim(wt[0], wt[-1]); ax.set_xlabel("time after picture onset, ms")
ax.set_title("Category matrix per window vs the whole-window matrix (T1-21)", loc="left", fontweight="bold", fontsize=10)
for a_ in axs:
    for s_ in ("top", "right"): a_.spines[s_].set_visible(False)
fig.suptitle(f"THINGS categories over time in human EEG (Alljoined, {nsub} people, 17 posterior channels, ~33 ms sliding window);  O. Henry, Oct 2026", fontsize=10.5)
out = f"{OUTD}/t1_cat_tc_{ts}.png"; fig.savefig(out, dpi=140, bbox_inches="tight"); say(f"figure {out}; done in {time.time() - t_start:.0f} s")
