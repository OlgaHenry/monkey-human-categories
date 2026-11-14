#!/usr/bin/env python3
"""
Animals step 1b (31.10.2026, Olga's own line): the brain's categories in a macaque OVER TIME, from the single-trial TVSD file
binned to 10 ms by tvsd_trials_pass1.py (trials x 30 bins x 1024 channels, raw channel order, -100 ... 199 ms).

What it does, in order:
  A. recovers the raw -> array channel order by matching each array-ordered channel of THINGS_normMUA.mat (test_MUA, 100 test
     images) to the raw channels (Hungarian assignment on the correlation over the 100 images); checked against the mapping file
     when that is downloaded;
  B. normalizes like the authors (per channel, per day: mean/std of the test trials in the area window), averages the 12 photos
     of each concept at every bin (all / odd / even photos) -> tvsd_concept_tc_<monkey>_<ts>.npz on the Traveling disk;
     cross-check: the area-window means must reproduce train_MUA of the authors' file (median r over concepts);
  C. the T1-21 category readers (28 categories, shrinkage LDA, 10-fold CV over the 1654 human-train concepts, odd/even photo
     halves, 200 human-test concepts held out) in a sliding 30 ms window at every 10 ms step, per area (V1, V4, IT):
     AUC(t), order reliability(t), category RDM(t) and its correlation with the human EEG RDM (T1-21, 0-642 ms);
     plus two fixed IT windows (early 70-110 ms, late 150-190 ms) saved in the format of t1_brain_confusions_pics.py;
  D. figure tvsd_tc_<monkey>_<ts>.png: AUC(t) per area for the strong categories, RDM similarity to humans over time.

    OMP_NUM_THREADS=2 nice -n 10 ~/muse-venv/bin/python -I tvsd_time_course.py monkeyN /Volumes/Traveling/eeg2026/tvsd/monkeyN/tvsd_trials_monkeyN_10ms_<ts>.npy
"""
import os, sys, csv, glob, time, h5py, numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr, pearsonr
from scipy.optimize import linear_sum_assignment
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
MONKEY = sys.argv[1]; BINNED = sys.argv[2]
TV = "/Volumes/Traveling/eeg2026/tvsd"; HERE = os.path.dirname(os.path.abspath(__file__)); ts = time.strftime("%Y%m%d_%H%M")
LOG = open(f"{HERE}/tvsd_tc_{MONKEY}_{ts}.log", "w"); t0 = time.time()
def say(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
AREAS = {"monkeyN": {"V1": (0, 512), "V4": (512, 768), "IT": (768, 1024)}, "monkeyF": {"V1": (0, 512), "IT": (512, 832), "V4": (832, 1024)}}[MONKEY]
WIN = {"V1": (25, 125), "V4": (50, 150), "IT": (75, 175)}          # the authors' windows, ms
ALPHA = 0.3; SMOOTH = 3                                             # sliding window = 3 bins = 30 ms
FIXED = {"IT-early": (70, 110), "IT-late": (150, 190)}

# ---- data ----
Y = np.load(BINNED, mmap_mode="r"); meta = np.load(BINNED.replace(".npy", "_meta.npz"), allow_pickle=False)
M = meta["ALLMAT"]; edges = meta["bin_edges"]; nb = len(edges); step = edges[1] - edges[0]; centers = edges + step / 2
ntr_all, _, nch = Y.shape; train_pic = M[1].astype(int); test_pic = M[2].astype(int); day = M[5].astype(int); ndays = day.max()
def bins_in(lo, hi): return np.where((edges >= lo) & (edges < hi))[0]
say(f"{MONKEY}: binned {Y.shape}, bins {edges[0]:.0f}..{edges[-1]:.0f} ms step {step:.0f}, {ndays} days")
with h5py.File(f"{TV}/{MONKEY}/THINGS_normMUA.mat", "r") as h:
    test_MUA = h["test_MUA"][()]; train_MUA = h["train_MUA"][()]; oracle = h["oracle"][()].ravel()
nm = np.load(f"{TV}/tvsd_image_names_{MONKEY if os.path.exists(f'{TV}/tvsd_image_names_{MONKEY}.npz') else 'monkeyN'}.npz", allow_pickle=False)
img_con = list(nm["train_concept"]); assert len(img_con) == train_pic.max()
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

FROM_TC = os.environ.get("TVSD_FROM_TC", "")          # a saved tvsd_concept_tc_*.npz: skip A and B (rerun of the readers only)
if FROM_TC:
    T_ = np.load(FROM_TC, allow_pickle=False); S = np.stack([T_["M_all"], T_["M_odd"], T_["M_even"]]); mapping = T_["mapping"]; cons = list(T_["cons"])
    ci_of = {u: i for i, u in enumerate(cons)}; nCon = len(cons); say(f"A/B skipped: concept time courses loaded from {FROM_TC}")
if not FROM_TC:
    # ---- A. channel order: raw -> array ----
    idx_te = np.where(test_pic > 0)[0]; Xte = np.asarray(Y[idx_te], np.float32); d_te = day[idx_te]; p_te = test_pic[idx_te]
    kb = bins_in(30, 170); A = np.zeros((100, nch))
    zte = np.zeros((len(idx_te), nch), np.float32)
    for d in range(1, ndays + 1):
        m = d_te == d; pool = Xte[m][:, kb, :].mean(1); zte[m] = (pool - pool.mean(0)) / (pool.std(0) + 1e-9)
    for i in range(100): A[i] = zte[p_te == i + 1].mean(0)
    def zcol(X): X = X - X.mean(0); return X / (np.sqrt((X ** 2).sum(0)) + 1e-9)
    Rm = zcol(A).T @ zcol(test_MUA)                                     # (raw, array)
    raw_of, arr_of = linear_sum_assignment(-np.nan_to_num(Rm)); order = np.argsort(arr_of); mapping = raw_of[order]   # array i <- raw mapping[i]
    rbest = Rm[mapping, np.arange(nch)]; second = np.sort(np.nan_to_num(Rm), 0)[-2, :]
    say(f"A. channel mapping by assignment: r(best) median {np.nanmedian(rbest):.3f}, min {np.nanmin(rbest):.3f}; channels with r < 0.5: {(rbest < 0.5).sum()}, "
        f"with best - second < 0.1: {((rbest - second) < 0.1).sum()}; identity order? {np.mean(mapping == np.arange(nch)):.2f}  [{time.time() - t0:.0f} s]")
    mp = glob.glob(f"{TV}/{MONKEY}/_logs/1024chns_mapping_*.mat")
    if mp:
        with h5py.File(mp[0], "r") as h: official = np.asarray(h["mapping"]).ravel().astype(int) - 1
        say(f"   official mapping file found: agreement with the recovered order {np.mean(official == mapping):.3f}"); mapping = official

    # ---- B. normalization per day and per-concept means at every bin ----
    area_of = np.zeros(nch, int); names_a = list(AREAS)
    for ai, (a, (lo, hi)) in enumerate(AREAS.items()): area_of[lo:hi] = ai
    area_raw = np.zeros(nch, int); area_raw[mapping] = area_of                  # area of each RAW channel
    mu = np.zeros((ndays + 1, nch), np.float32); sd = np.ones((ndays + 1, nch), np.float32)
    for ai, a in enumerate(names_a):
        kw = bins_in(*WIN[a]); chs = np.where(area_raw == ai)[0]
        for d in range(1, ndays + 1):
            pool = Xte[d_te == d][:, kw, :][:, :, chs].mean(1); mu[d, chs] = pool.mean(0); sd[d, chs] = pool.std(0) + 1e-9
    del Xte, zte
    cons = sorted(set(img_con)); ci_of = {u: i for i, u in enumerate(cons)}; nCon = len(cons)
    pic_con = np.array([ci_of[u] for u in img_con]); pos = np.zeros(len(img_con), int); cnt = {}
    for k, c in enumerate(pic_con): pos[k] = cnt.get(c, 0); cnt[c] = pos[k] + 1
    assert all(v == 12 for v in cnt.values())
    S = np.zeros((3, nCon, nb, nch), np.float32)                                # all, odd photos, even photos (sums)
    BL = 2048
    for a0 in range(0, ntr_all, BL):
        b0 = min(a0 + BL, ntr_all); sl = slice(a0, b0); tp = train_pic[sl]; keep = tp > 0
        if not keep.any(): continue
        Z = (np.asarray(Y[sl], np.float32)[keep] - mu[day[sl][keep]][:, None, :]) / sd[day[sl][keep]][:, None, :]
        cc = pic_con[tp[keep] - 1]; pp = pos[tp[keep] - 1]
        for c in np.unique(cc):
            m = cc == c; S[0, c] += Z[m].sum(0); S[1, c] += Z[m & (pp % 2 == 0)].sum(0); S[2, c] += Z[m & (pp % 2 == 1)].sum(0)
        if (a0 // BL) % 4 == 0: say(f"   concept means: {b0}/{ntr_all} trials  [{time.time() - t0:.0f} s]")
    S[0] /= 12; S[1] /= 6; S[2] /= 6
    S = S[:, :, :, mapping]                                                     # -> array channel order
    # cross-check against the authors' train_MUA (per concept means in the area window)
    chk = []
    for ai, a in enumerate(names_a):
        kw = bins_in(*WIN[a]); lo, hi = AREAS[a]; mine = S[0][:, kw, lo:hi].mean(1)
        theirs = np.array([train_MUA[pic_con == c][:, lo:hi].mean(0) for c in range(nCon)])
        r = np.array([pearsonr(mine[:, j], theirs[:, j])[0] if np.isfinite(theirs[:, j]).all() and mine[:, j].std() > 0 else np.nan for j in range(hi - lo)])
        chk.append(r); say(f"B. {a}: my window means vs authors' train_MUA, r over {nCon} concepts: median {np.nanmedian(r):.3f}, 10th pct {np.nanpercentile(r, 10):.3f}")
    out_tc = f"{os.path.dirname(BINNED)}/tvsd_concept_tc_{MONKEY}_{ts}.npz"
    np.savez(out_tc, cons=np.array(cons), M_all=S[0], M_odd=S[1], M_even=S[2], mapping=mapping, rbest=rbest, bin_edges=edges, oracle=oracle,
             areas=np.array(names_a), area_lo=np.array([AREAS[a][0] for a in names_a]), area_hi=np.array([AREAS[a][1] for a in names_a]), check_r=np.concatenate(chk),
             note=f"TVSD {MONKEY}: per-concept mean normalized MUA (per channel, per day z by the test trials in the area window) at every {step:.0f} ms bin, array channel order")
    say(f"   saved {out_tc} ({os.path.getsize(out_tc) / 1e9:.2f} GB)  [{time.time() - t0:.0f} s]")

# ---- C. readers over time ----
def fit_readers(F, Yc, alpha):
    n, p = F.shape; m = F.mean(0); Fc = F - m; Sc = Fc.T @ Fc / n; out = []
    for j in range(Yc.shape[1]):
        y = Yc[:, j] > 0; mu1 = Fc[y].mean(0); mu0 = Fc[~y].mean(0)
        Sw = (Fc[y] - mu1).T @ (Fc[y] - mu1) + (Fc[~y] - mu0).T @ (Fc[~y] - mu0); Sw /= (n - 2)
        lam, V = np.linalg.eigh(Sw); lam = np.maximum(lam, 0); tr = lam.mean(); Vd = V.T @ (mu1 - mu0)
        w = V @ (Vd / ((1 - alpha) * lam + alpha * tr)); w /= np.sqrt(w @ Sc @ w); out.append((w, m))
    return out
def score(readers, F): return np.column_stack([(F - m) @ w for w, m in readers])
itr = np.array([ci_of[u] for u in hum_tr]); ite = np.array([ci_of[u] for u in hum_te])
rng = np.random.default_rng(0); fold = rng.permutation(len(hum_tr)) % 10; iu = np.triu_indices(len(BASE), 1)
def run_window(Fall, Fodd, Feven, ch):
    """Fall etc: (nCon, nch) features for one time window; returns dict of AUCs, reliabilities, RDM, scores."""
    def prep(Mx, rows, m_=None, s_=None):
        F = Mx[rows][:, ch].astype(np.float64)
        if m_ is None: m_, s_ = F.mean(0), F.std(0) + 1e-9
        return (F - m_) / s_, m_, s_
    Z = np.zeros((len(hum_tr), nC)); Za = np.zeros_like(Z); Zb = np.zeros_like(Z)
    for k in range(10):
        trn, tst = itr[fold != k], itr[fold == k]
        F, m_, s_ = prep(Fall, trn); rd = fit_readers(F, Ytr[fold != k], ALPHA)
        Z[fold == k] = score(rd, prep(Fall, tst, m_, s_)[0]); Za[fold == k] = score(rd, prep(Fodd, tst, m_, s_)[0]); Zb[fold == k] = score(rd, prep(Feven, tst, m_, s_)[0])
    F, m_, s_ = prep(Fall, itr); rd = fit_readers(F, Ytr, ALPHA); Zte = score(rd, prep(Fall, ite, m_, s_)[0])
    auc = np.array([roc_auc_score(Ytr[:, j], Z[:, j]) for j in range(nC)])
    auc_te = np.array([roc_auc_score(Yte[:, j], Zte[:, j]) if 5 <= Yte[:, j].sum() <= len(hum_te) - 5 else np.nan for j in range(nC)])
    rel = np.array([spearmanr(Za[:, j], Zb[:, j])[0] for j in range(nC)])
    G = np.array([F[Ytr[:, j] > 0].mean(0) for j in range(len(BASE))]); G -= G.mean(0); Cm = np.corrcoef(G)
    Ga = np.array([prep(Fodd, itr, m_, s_)[0][Ytr[:, j] > 0].mean(0) for j in range(len(BASE))]); Ga -= Ga.mean(0)
    Gb = np.array([prep(Feven, itr, m_, s_)[0][Ytr[:, j] > 0].mean(0) for j in range(len(BASE))]); Gb -= Gb.mean(0)
    return dict(auc=auc, auc_te=auc_te, rel=rel, C=Cm, r_rdm=pearsonr(Cm[iu], C_h[iu])[0], r_half=pearsonr(np.corrcoef(Ga)[iu], np.corrcoef(Gb)[iu])[0],
                Z=Z.astype(np.float32), Za=Za.astype(np.float32), Zb=Zb.astype(np.float32), Zte=Zte.astype(np.float32))
good = (oracle > 0.2) & np.isfinite(S[0]).all((0, 1)) & (S[0][:, bins_in(50, 150), :].std(0).mean(0) > 0)
def smooth(k): ks = np.arange(max(0, k - SMOOTH // 2), min(nb, k + SMOOTH // 2 + 1)); return [S[i][:, ks, :].mean(1) for i in range(3)]
TC = {a: dict(auc=np.full((nb, nC), np.nan), auc_te=np.full((nb, nC), np.nan), rel=np.full((nb, nC), np.nan), C=np.full((nb, len(BASE), len(BASE)), np.nan),
              r_rdm=np.full(nb, np.nan), r_half=np.full(nb, np.nan), Z=np.zeros((nb, len(hum_tr), nC), np.float32), Za=np.zeros((nb, len(hum_tr), nC), np.float32),
              Zb=np.zeros((nb, len(hum_tr), nC), np.float32)) for a in names_a}
for a in names_a:
    lo, hi = AREAS[a]; ch = np.where(good[lo:hi])[0] + lo; say(f"\nC. {a}: {len(ch)} channels (oracle > 0.2); sliding {SMOOTH * step:.0f} ms window")
    for k in range(nb):
        Fa, Fo, Fe = smooth(k); r = run_window(Fa, Fo, Fe, ch)
        for key in ("auc", "auc_te", "rel", "C", "r_rdm", "r_half", "Z", "Za", "Zb"): TC[a][key][k] = r[key]
        if k % 3 == 0: say(f"   {centers[k]:5.0f} ms: RDM r with human {r['r_rdm']:.2f} (half {r['r_half']:.2f}); " +
                           " ".join(f"{c.split()[0][:5]} {r['auc'][j]:.2f}" for j, c in enumerate(CATS) if c in ("animal", "bird", "body part", "food", "plant", "clothing", "vehicle", "tool")) + f"  [{time.time() - t0:.0f} s]")
    # fixed windows in the pics format
    for nm_, (w0, w1) in FIXED.items():
        if not nm_.startswith(a): continue
        ks = bins_in(w0, w1); r = run_window(*[S[i][:, ks, :].mean(1) for i in range(3)], ch)
        np.savez(f"{HERE}/tvsd_conf_{MONKEY}_{nm_}_{ts}.npz", cats=np.array(CATS), subs=np.array(["odd photos", "even photos"]), tr_con=np.array(hum_tr), Ytr=Ytr.astype(np.int8),
                 Ztr=np.stack([r["Za"], r["Zb"]]), Zh=np.stack([np.stack([r["Za"], r["Zb"]])] * 2), AUCtr=np.stack([r["auc"], r["auc"]]), AUCc=r["auc"], PICK=np.zeros((2, nC), int),
                 Zcv=r["Z"], Zte=r["Zte"], te_con=np.array(hum_te), C=r["C"], note=f"TVSD {MONKEY} {a} {w0}-{w1} ms: T1-21 readers, 10-fold CV over concepts; Ztr = odd/even photo halves")
        say(f"   fixed window {nm_} {w0}-{w1} ms: RDM r with human {r['r_rdm']:.2f}; " + " ".join(f"{c}: {r['auc'][j]:.2f}" for j, c in enumerate(CATS) if r["auc"][j] >= 0.85))
np.savez(f"{HERE}/tvsd_tc_{MONKEY}_{ts}.npz", cats=np.array(CATS), base=np.array(BASE), areas=np.array(names_a), centers=centers, bin_edges=edges, tr_con=np.array(hum_tr), Ytr=Ytr.astype(np.int8),
         human_C=C_h, human_auc=np.array([AUC_h[cats_h.index(c)] for c in CATS]), good=good, **{f"{a}_{k}": v for a in names_a for k, v in TC[a].items()},
         note=f"TVSD {MONKEY}: category readers in a sliding {SMOOTH * step:.0f} ms window every {step:.0f} ms; 10-fold CV over concepts; Z/Za/Zb per bin")
say(f"saved tvsd_tc_{MONKEY}_{ts}.npz  [{time.time() - t0:.0f} s]")

# ---- D. figure ----
SHOW = ["food", "plant", "vegetable", "fruit", "animal", "land animal", "bird", "insect", "body part", "clothing", "vehicle", "tool", "electronic device", "furniture"]
SHOW = [c for c in SHOW if c in CATS]; cmap = plt.get_cmap("tab20"); col = {c: cmap(i) for i, c in enumerate(SHOW)}
fig, axs = plt.subplots(1, 4, figsize=(21, 6.2), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.9], wspace=0.25))
for ai, a in enumerate(names_a):
    ax = axs[ai]
    for c in SHOW: ax.plot(centers, TC[a]["auc"][:, CATS.index(c)], color=col[c], lw=2 if c in ("animal", "food", "body part", "bird") else 1.2, label=c)
    ax.axhline(0.5, color="#999", ls="--", lw=0.8); ax.axvline(0, color="#999", lw=0.8); ax.axvspan(*WIN[a], color="#eee", zorder=0)
    ax.set_ylim(0.4, 1.0); ax.set_xlim(centers[0], centers[-1]); ax.set_xlabel("time after picture onset, ms"); ax.set_title(f"{a}  ({int(good[AREAS[a][0]:AREAS[a][1]].sum())} channels)", loc="left", fontweight="bold")
    if ai == 0: ax.set_ylabel("AUC, category vs all the rest (new concepts)")
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axs[2].legend(fontsize=7.5, ncol=2, frameon=False, loc="lower right")
ax = axs[3]; colA = {"IT": "#c8393b", "V4": "#d9802b", "V1": "#2e6fbd"}
for a in names_a: ax.plot(centers, TC[a]["r_rdm"], color=colA[a], lw=2, label=f"{a} vs human EEG RDM"); ax.plot(centers, TC[a]["r_half"], color=colA[a], lw=1, ls=":", label=f"{a} split-half (ceiling)")
ax.axhline(0, color="#999", lw=0.8); ax.axvline(0, color="#999", lw=0.8); ax.set_ylim(-0.2, 1); ax.set_xlim(centers[0], centers[-1]); ax.set_xlabel("time after picture onset, ms")
ax.set_title("Category matrix: likeness to human EEG", loc="left", fontweight="bold"); ax.legend(fontsize=7.5, frameon=False, loc="upper left")
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.suptitle(f"THINGS categories over time in a macaque (TVSD {MONKEY}, {SMOOTH * step:.0f} ms sliding window, grey = the authors' window per area); human EEG RDM = Alljoined 20 people, 0-642 ms;  O. Henry, Oct 2026", fontsize=10.5)
out = f"{HERE}/tvsd_tc_{MONKEY}_{ts}.png"; fig.savefig(out, dpi=140, bbox_inches="tight"); say("figure", out, f"[{time.time() - t0:.0f} s]")
