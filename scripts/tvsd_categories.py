#!/usr/bin/env python3
"""
Animals step 1 (30.10.2026, Olga's own line, not the challenge): the brain's categories in a MACAQUE on the same THINGS pictures.
Data: TVSD (Papale, Wang, Self, Roelfsema, Neuron 2025; G-Node 10.12751/g-node.hc7zlv, CC BY 4.0), file THINGS_normMUA.mat:
normalized multi-unit activity averaged in one window per area (V1 25-125 ms, V4 50-150, IT 75-175), 1024 channels,
22 248 THINGS photos = 1854 concepts x 12 photos, one presentation each. Channel order in this file is already by array:
monkeyN V1 1-512, V4 513-768, IT 769-1024; monkeyF V1 1-512, IT 513-832, V4 833-1024 (norm_MUA.m and GIN issue 2).

Same recipe as T1-21 on the human EEG: per-concept mean, 26 THINGS categories + land/water animal, shrinkage-LDA one-vs-rest.
Honesty: readers are fit on the 1654 concepts the humans were trained on, scored by 10-fold cross-validation over concepts
(a concept is never scored by a reader that saw it); the two halves of a concept's photos (odd / even photo) are scored
separately for reliability; the 200 human test concepts are a true hold-out, scored once by readers fit on all 1654.
Outputs per monkey: tvsd_cat_<monkey>_<ts>.{log,npz} and per area tvsd_conf_<monkey>_<area>_<ts>.npz in the format that
t1_brain_confusions_pics.py reads (Ztr = the two photo halves in place of people), plus a figure tvsd_cat_<monkey>_<ts>.png.

    OMP_NUM_THREADS=2 nice -n 10 ~/muse-venv/bin/python tvsd_categories.py monkeyN
"""
import os, sys, csv, glob, time, h5py, numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr, pearsonr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
MONKEY = sys.argv[1] if len(sys.argv) > 1 else "monkeyN"
TV = "/Volumes/Traveling/eeg2026/tvsd"; TR = "/Volumes/Traveling/eeg2026/track1"; HERE = os.path.dirname(os.path.abspath(__file__)); ts = time.strftime("%Y%m%d_%H%M")
LOG = open(f"{HERE}/tvsd_cat_{MONKEY}_{ts}.log", "w"); t0 = time.time()
def say(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
newest = lambda pat: sorted(f for f in glob.glob(pat) if not os.path.basename(f).startswith("._"))[-1]
AREAS = {"monkeyN": {"V1": (0, 512), "V4": (512, 768), "IT": (768, 1024)}, "monkeyF": {"V1": (0, 512), "IT": (512, 832), "V4": (832, 1024)}}[MONKEY]
ALPHA = 0.3

# ---- images, concepts, categories (the human T1-21 definitions) ----
nm = np.load(f"{TV}/tvsd_image_names_{MONKEY}.npz", allow_pickle=False); img_con = list(nm["train_concept"]); img_file = list(nm["train_file"])
H = np.load(f"{HERE}/t1_brain_categories_20261029_2145.npz", allow_pickle=False)
BASE = list(H["base"]); hum_tr = list(H["tr_con"]); hum_te = list(H["te_con"]); C_h = H["C"]; AUC_h = H["AUCtr_c"]; cats_h = list(H["cats"])
R = {r["uniqueID"]: r for r in csv.DictReader(open("/Volumes/Traveling/mac-backup/muse-lab/things_eeg1/concepts.tsv"), delimiter="\t")}
def split(x): return {s.strip() for s in x.split(",") if s.strip()}
top = {u: split(R[u]["Top-down Category (manual selection)"]) for u in R}; bot = {u: split(R[u]["All Bottom-up Categories"]) for u in R}
WATER = {"fish", "sea animal", "reptile", "amphibian", "sea creature", "shellfish", "crustacean", "mollusk", "aquatic animal", "sea life",
         "saltwater fish", "sea mammal", "snake", "worm", "larva", "spider", "invertebrate"}
def flags(u):
    f = {c: (c in top[u]) for c in BASE}
    f["land animal"] = ("animal" in top[u]) and not ("bird" in top[u]) and not ("insect" in top[u]) and not (bot[u] & WATER)
    f["water animal"] = ("animal" in top[u]) and not ("bird" in top[u]) and not ("insect" in top[u]) and bool(bot[u] & WATER)
    return f
CATS = BASE + ["land animal", "water animal"]; nC = len(CATS)
Ytr = np.array([[flags(u)[c] for c in CATS] for u in hum_tr], float); Yte = np.array([[flags(u)[c] for c in CATS] for u in hum_te], bool)

# ---- per-concept means from the 12 photos (all, odd photos, even photos) ----
with h5py.File(f"{TV}/{MONKEY}/THINGS_normMUA.mat", "r") as h:
    X = h["train_MUA"][()].astype(np.float32); oracle = h["oracle"][()].ravel(); snr = h["SNR_max"][()].ravel()
say(f"{MONKEY}: train_MUA {X.shape}, oracle median {np.nanmedian(oracle):.2f}, channels with oracle > 0.2: {(oracle > 0.2).sum()}  [{time.time() - t0:.0f} s]")
con_idx = {}
for k, u in enumerate(img_con): con_idx.setdefault(u, []).append(k)
assert all(len(v) == 12 for v in con_idx.values())
def cmean(cons, which):
    out = np.zeros((len(cons), X.shape[1]), np.float32)
    for i, u in enumerate(cons):
        ids = con_idx[u]; ids = ids if which == "all" else ids[0::2] if which == "odd" else ids[1::2]
        out[i] = np.nanmean(X[ids], 0)
    return out
Mtr, Mtr_a, Mtr_b, Mte = cmean(hum_tr, "all"), cmean(hum_tr, "odd"), cmean(hum_tr, "even"), cmean(hum_te, "all")
good = (oracle > 0.2) & np.isfinite(Mtr).all(0) & (Mtr.std(0) > 0)
for a, (lo, hi) in AREAS.items(): say(f"  {a}: {hi - lo} channels, {good[lo:hi].sum()} kept (oracle > 0.2)")

# ---- readers (same maths as T1-21), 10-fold over concepts ----
def fit_readers(F, Y, alpha):
    n, p = F.shape; m = F.mean(0); Fc = F - m; S = Fc.T @ Fc / n; out = []
    for j in range(Y.shape[1]):
        y = Y[:, j] > 0; mu1 = Fc[y].mean(0); mu0 = Fc[~y].mean(0)
        Sw = (Fc[y] - mu1).T @ (Fc[y] - mu1) + (Fc[~y] - mu0).T @ (Fc[~y] - mu0); Sw /= (n - 2)
        lam, V = np.linalg.eigh(Sw); lam = np.maximum(lam, 0); tr = lam.mean(); Vd = V.T @ (mu1 - mu0)
        w = V @ (Vd / ((1 - alpha) * lam + alpha * tr)); w /= np.sqrt(w @ S @ w); out.append((w, m))
    return out
def score(readers, F): return np.column_stack([(F - m) @ w for w, m in readers])
rng = np.random.default_rng(0); fold = rng.permutation(len(hum_tr)) % 10
RES = {}
for a, (lo, hi) in AREAS.items():
    ch = np.where(good[lo:hi])[0] + lo
    def prep(M, mu=None, sd=None):
        F = M[:, ch].astype(np.float64)
        if mu is None: mu, sd = F.mean(0), F.std(0) + 1e-9
        return (F - mu) / sd, mu, sd
    Z = np.zeros((len(hum_tr), nC)); Za = np.zeros_like(Z); Zb = np.zeros_like(Z)
    for k in range(10):
        trn, tst = fold != k, fold == k
        F, mu, sd = prep(Mtr[trn]); rd = fit_readers(F, Ytr[trn], ALPHA)
        Z[tst] = score(rd, prep(Mtr[tst], mu, sd)[0]); Za[tst] = score(rd, prep(Mtr_a[tst], mu, sd)[0]); Zb[tst] = score(rd, prep(Mtr_b[tst], mu, sd)[0])
    F, mu, sd = prep(Mtr); rd = fit_readers(F, Ytr, ALPHA); Zte = score(rd, prep(Mte, mu, sd)[0])
    auc = np.array([roc_auc_score(Ytr[:, j], Z[:, j]) for j in range(nC)])
    auc_a = np.array([roc_auc_score(Ytr[:, j], Za[:, j]) for j in range(nC)]); auc_b = np.array([roc_auc_score(Ytr[:, j], Zb[:, j]) for j in range(nC)])
    auc_te = np.array([roc_auc_score(Yte[:, j], Zte[:, j]) if 5 <= Yte[:, j].sum() <= len(hum_te) - 5 else np.nan for j in range(nC)])
    rel = np.array([spearmanr(Za[:, j], Zb[:, j])[0] for j in range(nC)])
    # category RDM as in T1-21: mean pattern per base category over its concepts, grand mean removed, Pearson between categories
    Fz = prep(Mtr)[0]; G = np.array([Fz[Ytr[:, j] > 0].mean(0) for j in range(len(BASE))]); G -= G.mean(0); Cm = np.corrcoef(G)
    iu = np.triu_indices(len(BASE), 1); r_rdm = pearsonr(Cm[iu], C_h[iu])[0]
    Ga = np.array([prep(Mtr_a, mu, sd)[0][Ytr[:, j] > 0].mean(0) for j in range(len(BASE))]); Ga -= Ga.mean(0)
    Gb = np.array([prep(Mtr_b, mu, sd)[0][Ytr[:, j] > 0].mean(0) for j in range(len(BASE))]); Gb -= Gb.mean(0)
    r_half = pearsonr(np.corrcoef(Ga)[iu], np.corrcoef(Gb)[iu])[0]
    RES[a] = dict(auc=auc, auc_a=auc_a, auc_b=auc_b, auc_te=auc_te, rel=rel, C=Cm, r_rdm=r_rdm, r_half=r_half, nch=len(ch))
    say(f"\n== {a} ({len(ch)} channels): category RDM vs human EEG RDM r = {r_rdm:.2f} (monkey split-half over photos r = {r_half:.2f})  [{time.time() - t0:.0f} s]")
    say(f"{'category':20s} {'n':>4s} {'AUC cv':>7s} {'half a/b':>9s} {'order r':>8s} {'hold-out 200':>12s}   human EEG")
    for j in np.argsort(-auc):
        hj = cats_h.index(CATS[j]) if CATS[j] in cats_h else None
        say(f"{CATS[j]:20s} {int(Ytr[:, j].sum()):4d} {auc[j]:7.3f} {auc_a[j]:4.2f}/{auc_b[j]:4.2f} {rel[j]:8.2f} {auc_te[j]:12.3f}   {AUC_h[hj] if hj is not None else float('nan'):.3f}")
    np.savez(f"{HERE}/tvsd_conf_{MONKEY}_{a}_{ts}.npz", cats=np.array(CATS), subs=np.array(["odd photos", "even photos"]), tr_con=np.array(hum_tr), Ytr=Ytr.astype(np.int8),
             Ztr=np.stack([Za, Zb]).astype(np.float32), Zh=np.stack([np.stack([Za, Zb]), np.stack([Za, Zb])]).astype(np.float32), AUCtr=np.stack([auc_a, auc_b]), AUCc=auc,
             PICK=np.zeros((2, nC), int), Zcv=Z.astype(np.float32), Zte=Zte.astype(np.float32), te_con=np.array(hum_te), C=Cm,
             note=f"TVSD {MONKEY} {a}: T1-21 readers on per-concept normMUA, 10-fold CV over concepts; Ztr = odd/even photo halves")
np.savez(f"{HERE}/tvsd_cat_{MONKEY}_{ts}.npz", cats=np.array(CATS), areas=np.array(list(AREAS)), **{f"{a}_{k}": v for a in AREAS for k, v in RES[a].items() if k != "nch"},
         good=good, oracle=oracle, human_C=C_h, human_auc=np.array([AUC_h[cats_h.index(c)] for c in CATS]))

# ---- figure: AUC per category, human vs monkey areas; RDMs ----
hum = np.array([AUC_h[cats_h.index(c)] for c in CATS]); order = np.argsort(hum)
fig = plt.figure(figsize=(17, 9)); gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1], wspace=0.45, left=0.12, right=0.98, top=0.88, bottom=0.08)
ax = fig.add_subplot(gs[0]); colA = {"IT": "#c8393b", "V4": "#d9802b", "V1": "#2e6fbd"}
for k, j in enumerate(order):
    ax.plot(hum[j], k, "s", color="k", ms=6, label="human EEG, 20 people" if k == 0 else None)
    for a in AREAS: ax.plot(RES[a]["auc"][j], k, "o", color=colA[a], ms=5, alpha=0.9, label=f"monkey {a}" if k == 0 else None)
ax.set_yticks(range(nC)); ax.set_yticklabels([CATS[j] for j in order], fontsize=8.5); ax.axvline(0.5, color="#999", ls="--", lw=0.8); ax.set_xlim(0.4, 1.0)
ax.set_xlabel("AUC, category vs all the rest (human: new person; monkey: new concepts)", fontsize=9); ax.legend(fontsize=8, loc="lower right", frameon=False)
ax.set_title("A. How readable each THINGS category is", loc="left", fontsize=11, fontweight="bold")
for s in ("top", "right"): ax.spines[s].set_visible(False)
from scipy.cluster.hierarchy import leaves_list
lo = leaves_list(H["Lk"])[::-1]
for p_, (ttl, M) in enumerate([("B. Human EEG, 20 people (T1-21)", C_h), (f"C. Monkey IT, {MONKEY}  (r with human = {RES['IT']['r_rdm']:.2f})", RES["IT"]["C"])]):
    axm = fig.add_subplot(gs[1 + p_]); im = axm.imshow(M[np.ix_(lo, lo)], cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    axm.set_xticks(range(len(lo))); axm.set_yticks(range(len(lo))); axm.set_xticklabels([BASE[i] for i in lo], rotation=90, fontsize=7.5); axm.set_yticklabels([BASE[i] for i in lo], fontsize=7.5)
    axm.set_title(ttl, loc="left", fontsize=11, fontweight="bold")
plt.colorbar(im, ax=axm, fraction=0.04, pad=0.02).set_label("correlation of mean patterns", fontsize=8)
fig.suptitle(f"The same THINGS categories in a macaque's visual cortex (TVSD, {MONKEY}, one window per area) and in human posterior EEG (Alljoined, 0-642 ms)\n"
             f"monkey RDM vs human RDM: IT r = {RES['IT']['r_rdm']:.2f}, V4 r = {RES['V4']['r_rdm']:.2f}, V1 r = {RES['V1']['r_rdm']:.2f}; categories in the human tree order;  O. Henry, Oct 2026", fontsize=10.5)
out = f"{HERE}/tvsd_cat_{MONKEY}_{ts}.png"; fig.savefig(out, dpi=140, bbox_inches="tight"); say("figure", out, f"[{time.time() - t0:.0f} s]")
