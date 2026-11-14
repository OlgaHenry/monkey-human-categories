#!/usr/bin/env python3
"""
T1-21 (29.10.2026): categories from the brain itself.
Which THINGS categories can a linear reader tell apart in a NEW person's posterior EEG, how the brain
groups those categories (RDM + dendrogram), and whether refined letters beat the old ones on the test set.

Honesty rule: everything is chosen on the TRAINING concepts (1654 concepts x 20 people, per-concept ERPs,
leave-one-person-out). The 200 test images are scored once, at the end, with the same held-out readers.

Data: erp/t1_erpc_sub-XX (half (2,1654,32,121) = per-concept averages of the 10 training photos),
      erp/t1_erp_sub-XX  (erp (200,32,121) = per-test-image averages over repeats).
Features: 17 posterior channels x samples 24..101 (0..642 ms), each person centred on their own training mean
and scaled per channel (T1-17 normalisation). Reader: shrinkage LDA one-vs-rest, alpha picked on one inner person.

Usage: OMP_NUM_THREADS=2 nice -n 10 ~/anaconda3/bin/python3 t1_brain_categories.py      (T1_QUICK=4 for a dry run on 4 people)
Outputs: t1_brain_categories_<ts>.{log,npz} and three figures _auc / _rdm / _test .png in ~/track1-olga.
"""
import os, sys, glob, csv, time, collections
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TR = "/Volumes/Traveling/eeg2026/track1"; HERE = os.path.dirname(os.path.abspath(__file__)); ts = time.strftime("%Y%m%d_%H%M")
QUICK = int(os.environ.get("T1_QUICK", "0")); t_start = time.time()
if QUICK: HERE = os.environ.get("T1_SCRATCH", HERE)
LOG = open(f"{HERE}/t1_brain_categories_{ts}.log", "w")
def say(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def newest(pat): fs = [f for f in sorted(glob.glob(pat)) if not os.path.basename(f).startswith("._")]; return fs[-1]
POST = ["P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2"]
subs = [f"{i:02d}" for i in range(1, 21)][:QUICK or 20]; nsub = len(subs)
ALPHAS = [0.03, 0.1, 0.3, 0.6]

# ---- concepts and categories ----
CL = np.load(newest(f"{TR}/t1_concept_letters_*.npz"), allow_pickle=False)
concept_all = CL["concept"]; Y = CL["Y"]; K = list(CL["keys"])
tr_con = list(concept_all[:16540][::10]); te_con = list(concept_all[16540:]); ntr, nte = len(tr_con), len(te_con)
assert ntr == 1654 and nte == 200
R = {r["uniqueID"]: r for r in csv.DictReader(open("/Volumes/Traveling/mac-backup/muse-lab/things_eeg1/concepts.tsv"), delimiter="\t")}
def split(x): return {s.strip() for s in x.split(",") if s.strip()}
top = {u: split(R[u]["Top-down Category (manual selection)"]) for u in R}
bot = {u: split(R[u]["All Bottom-up Categories"]) for u in R}
WATER = {"fish", "sea animal", "reptile", "amphibian", "sea creature", "shellfish", "crustacean", "mollusk", "aquatic animal", "sea life",
         "saltwater fish", "sea mammal", "snake", "worm", "larva", "spider", "invertebrate"}
TOP = ["animal", "bird", "insect", "food", "fruit", "vegetable", "dessert", "drink", "plant", "clothing", "clothing accessory", "body part",
       "vehicle", "part of car", "furniture", "home decor", "container", "tool", "kitchen tool", "kitchen appliance", "electronic device",
       "sports equipment", "musical instrument", "weapon", "toy", "office supply", "medical equipment"]
def flags(u):
    f = {c: (c in top[u]) for c in TOP}
    f["land animal"] = f["animal"] and not f["bird"] and not f["insect"] and not (bot[u] & WATER)
    f["water animal"] = f["animal"] and not f["bird"] and not f["insect"] and bool(bot[u] & WATER)
    f["all clothing"] = f["clothing"] or f["clothing accessory"]
    f["body group"] = f["land animal"] or f["all clothing"] or f["body part"]
    f["animal+clothing"] = f["animal"] or f["all clothing"] or f["body part"]
    f["sweet/fruit"] = f["fruit"] or f["dessert"]
    f["vehicle+furniture"] = f["vehicle"] or f["furniture"]
    f["small manipulable"] = f["tool"] or f["kitchen tool"] or f["office supply"] or f["weapon"]
    return f
OLD = {"old animate": "живое", "old worn_on_body": "на-теле", "old animal_body": "живое-тело", "old food": "еда", "old handheld": "в-руку", "old ride_or_sit": "сидишь-едешь"}
def table(cons, rows):
    M = {c: np.array([flags(u)[c] for u in cons]) for c in list(TOP) + ["land animal", "water animal", "all clothing", "body group", "animal+clothing", "sweet/fruit", "vehicle+furniture", "small manipulable"]}
    for en, ru in OLD.items(): M[en] = Y[rows, K.index(ru)].astype(bool)
    return M
Mtr = table(tr_con, np.arange(0, 16540, 10)); Mte = table(te_con, np.arange(16540, 16740))
CATS = [c for c in Mtr if Mtr[c].sum() >= 15 and (~Mtr[c]).sum() >= 15]; nC = len(CATS)
say(f"{nC} categories with >= 15 training concepts:")
for c in CATS: say(f"  {c:20s} train {Mtr[c].sum():4d}   test {Mte[c].sum():3d}   e.g. " + ", ".join(np.array(tr_con)[Mtr[c]][:6]))

# ---- features ----
d0 = np.load(newest(f"{TR}/erp/t1_erpc_sub-01_*.npz"), allow_pickle=False); t = d0["times"]; W0, W1 = 24, 102; tau = np.arange(W0, W1); nt = len(tau); nch = len(POST); p = nch * nt
def feats(X, ch_list):
    idx = [list(ch_list).index(c) for c in POST]; return X[:, idx][:, :, tau].reshape(len(X), -1).astype(np.float64)
FZ, FT, HALF = {}, {}, {}
for o, sub in enumerate(subs):
    e = np.load(newest(f"{TR}/erp/t1_erpc_sub-{sub}_*.npz"), allow_pickle=False); H = e["half"]; F = feats(H.mean(0), e["ch"])
    m = F.mean(0); sd = np.sqrt(((F - m) ** 2).mean(0)).reshape(nch, nt).mean(1); sc = np.repeat(sd, nt)
    FZ[o] = ((F - m) / sc).astype(np.float32); HALF[o] = [((feats(H[h], e["ch"]) - m) / sc).astype(np.float32) for h in range(2)]
    g = np.load(newest(f"{TR}/erp/t1_erp_sub-{sub}_*.npz"), allow_pickle=False); FT[o] = ((feats(g["erp"], g["ch"]) - m) / sc).astype(np.float32); del e, g, H, F
    say(f"loaded sub-{sub}  [{time.time() - t_start:.0f} s]")
say(f"features: {nch} channels x {nt} samples ({t[W0]*1000:.0f}-{t[W1-1]*1000:.0f} ms), p = {p}")

# ---- leave-one-person-out readers, one per category ----
Ytr = np.column_stack([Mtr[c] for c in CATS]).astype(np.float64)
def stats(people):
    S = np.zeros((p, p)); s1 = np.zeros(p); s11 = np.zeros((nC, p)); n = 0
    for o in people:
        F = FZ[o].astype(np.float64); S += F.T @ F; s1 += F.sum(0); s11 += Ytr.T @ F; n += len(F)
    return S, s1, s11, n
def readers(P):
    """for every category: list over alphas of weight vectors (unit output sd over the pool)"""
    S, s1, s11, n = P; n1 = Ytr.sum(0) * (n / ntr); out = []
    for j in range(nC):
        mu1 = s11[j] / n1[j]; mu0 = (s1 - s11[j]) / (n - n1[j])
        Sw = (S - n1[j] * np.outer(mu1, mu1) - (n - n1[j]) * np.outer(mu0, mu0)) / (n - 2)
        lam, V = np.linalg.eigh(Sw); lam = np.maximum(lam, 0); tr = lam.mean(); Vd = V.T @ (mu1 - mu0)
        ws = []
        for a in ALPHAS:
            w = V @ (Vd / ((1 - a) * lam + a * tr)); w /= np.sqrt(w @ (S / n) @ w); ws.append(w)
        out.append(ws)
    return out
Ztr = np.zeros((nsub, ntr, nC), np.float32); Zte = np.zeros((nsub, nte, nC), np.float32); AUCtr = np.zeros((nsub, nC)); PICK = np.zeros((nsub, nC), int)
for s in range(nsub):
    O = [o for o in range(nsub) if o != s]; v = O[0]; inner = [o for o in O if o != v] or O
    Rv = readers(stats(inner)); Fv = FZ[v].astype(np.float64)
    for j in range(nC):
        a = [roc_auc_score(Ytr[:, j], Fv @ w) for w in Rv[j]]; PICK[s, j] = int(np.argmax(a))
    Rs = readers(stats(O)); Fs = FZ[s].astype(np.float64); Ft = FT[s].astype(np.float64)
    for j in range(nC):
        w = Rs[j][PICK[s, j]]; Ztr[s, :, j] = Fs @ w; Zte[s, :, j] = Ft @ w; AUCtr[s, j] = roc_auc_score(Ytr[:, j], Ztr[s, :, j])
    say(f"held-out {subs[s]}: " + " ".join(f"{c.split()[0][:6]} {AUCtr[s, j]:.2f}" for j, c in enumerate(CATS)) + f"  [{time.time() - t_start:.0f} s]")
Ztr_c = Ztr.mean(0); Zte_c = Zte.mean(0)
AUCtr_c = np.array([roc_auc_score(Ytr[:, j], Ztr_c[:, j]) for j in range(nC)])
Yte = np.column_stack([Mte[c] for c in CATS]).astype(bool)
AUCte = np.full((nsub, nC), np.nan); AUCte_c = np.full(nC, np.nan)
for j in range(nC):
    if 5 <= Yte[:, j].sum() <= nte - 5:
        AUCte[:, j] = [roc_auc_score(Yte[:, j], Zte[s, :, j]) for s in range(nsub)]; AUCte_c[j] = roc_auc_score(Yte[:, j], Zte_c[:, j])
say("\n==== cross-person readability per category (train concepts, leave-one-person-out) ====")
say(f"{'category':20s} {'n_tr':>5s} {'AUC/person':>11s} {'min-max':>11s} {'consensus':>9s} | {'n_te':>4s} {'test/person':>11s} {'test cons':>9s}")
order = np.argsort(-AUCtr.mean(0))
for j in order:
    c = CATS[j]; say(f"{c:20s} {int(Ytr[:, j].sum()):5d} {AUCtr[:, j].mean():11.3f} {AUCtr[:, j].min():5.2f}-{AUCtr[:, j].max():4.2f} {AUCtr_c[j]:9.3f} | {int(Yte[:, j].sum()):4d} "
                     + (f"{np.nanmean(AUCte[:, j]):11.3f} {AUCte_c[j]:9.3f}" if not np.isnan(AUCte_c[j]) else f"{'(too few)':>11s} {'':9s}"))

# ---- what each reader thinks of each category (consensus train scores, standardised) ----
CONF = np.zeros((nC, nC))
for j in range(nC):
    z = (Ztr_c[:, j] - Ztr_c[:, j].mean()) / Ztr_c[:, j].std()
    for k in range(nC): CONF[j, k] = z[Ytr[:, k] > 0].mean()
say("\n==== reader of row category, mean standardised score on column category (top 3 foreign categories per reader) ====")
for j in range(nC):
    foreign = [(CONF[j, k], CATS[k]) for k in range(nC) if k != j and not (Ytr[:, j] * Ytr[:, k]).sum() / Ytr[:, k].sum() > 0.5]
    foreign.sort(reverse=True); say(f"  {CATS[j]:20s} own {CONF[j, j]:+.2f} | " + ", ".join(f"{n} {v:+.2f}" for v, n in foreign[:3]) + " | lowest " + ", ".join(f"{n} {v:+.2f}" for v, n in foreign[-2:]))

# ---- the brain's own grouping: RDM of base categories from mean patterns ----
BASE = [c for c in TOP if c in CATS]; nB = len(BASE)
def cat_means(people, halfsel=None):
    G = np.zeros((nB, p))
    for o in people:
        F = (FZ[o] if halfsel is None else HALF[o][halfsel]).astype(np.float64)
        for i, c in enumerate(BASE): G[i] += F[Mtr[c]].mean(0) / len(people)
    return G
G = cat_means(range(nsub)); G -= G.mean(0)
C = np.corrcoef(G); D = 1 - C
iu = np.triu_indices(nB, 1)
Ga = cat_means(range(0, nsub, 2)); Gb = cat_means(range(1, nsub, 2)); Ga -= Ga.mean(0); Gb -= Gb.mean(0)
rel_people = np.corrcoef(np.corrcoef(Ga)[iu], np.corrcoef(Gb)[iu])[0, 1]
Ha = cat_means(range(nsub), 0); Hb = cat_means(range(nsub), 1); Ha -= Ha.mean(0); Hb -= Hb.mean(0)
rel_half = np.corrcoef(np.corrcoef(Ha)[iu], np.corrcoef(Hb)[iu])[0, 1]
say(f"\n==== RDM of {nB} base categories: split-half reliability over people r = {rel_people:.2f}, over photo halves r = {rel_half:.2f} ====")
Lk = linkage(D[iu], method="average"); leaves = leaves_list(Lk)
say("dendrogram order: " + " | ".join(BASE[i] for i in leaves))
for i in range(nB):
    near = np.argsort(D[i]); say(f"  {BASE[i]:20s} nearest: " + ", ".join(f"{BASE[k]} {C[i, k]:+.2f}" for k in near[1:4]) + f"; farthest {BASE[near[-1]]} {C[i, near[-1]]:+.2f}")

# ---- refined letters versus old ones on the TEST set (one look) ----
PAIRS = [("old animate", "land animal"), ("old animate", "animal"), ("old worn_on_body", "all clothing"), ("old worn_on_body", "clothing"),
         ("old animal_body", "body group"), ("old animal_body", "animal+clothing"), ("old food", "food"), ("old food", "sweet/fruit"),
         ("old ride_or_sit", "vehicle"), ("old ride_or_sit", "vehicle+furniture"), ("old handheld", "tool"), ("old handheld", "small manipulable")]
say("\n==== test set (200 images, 20 held-out people): old letter vs refined category ====")
TESTROWS = []
for a, b in PAIRS:
    if a in CATS and b in CATS:
        ja, jb = CATS.index(a), CATS.index(b)
        say(f"  {a:18s} train {AUCtr[:, ja].mean():.3f} test {np.nanmean(AUCte[:, ja]):.3f} (n={int(Yte[:, ja].sum())})   ->   {b:18s} train {AUCtr[:, jb].mean():.3f} test {np.nanmean(AUCte[:, jb]):.3f} (n={int(Yte[:, jb].sum())})")
        TESTROWS.append((a, b, AUCtr[:, ja].mean(), np.nanmean(AUCte[:, ja]), AUCtr[:, jb].mean(), np.nanmean(AUCte[:, jb]), int(Yte[:, ja].sum()), int(Yte[:, jb].sum())))

np.savez(f"{HERE}/t1_brain_categories_{ts}.npz", cats=np.array(CATS), base=np.array(BASE), subs=np.array(subs), AUCtr=AUCtr, AUCtr_c=AUCtr_c, AUCte=AUCte, AUCte_c=AUCte_c,
         CONF=CONF, C=C, Lk=Lk, rel_people=rel_people, rel_half=rel_half, Ytr=Ytr.astype(np.int8), Yte=Yte.astype(np.int8), Ztr_c=Ztr_c, Zte_c=Zte_c, PICK=PICK,
         tr_con=np.array(tr_con), te_con=np.array(te_con), note="T1-21: LOPO shrinkage-LDA one-vs-rest readers per THINGS category on per-concept ERPs, 17 posterior channels 0-642 ms")

# ---- figures ----
# 1. readability bars
fig, ax = plt.subplots(figsize=(9, 0.32 * nC + 1.6))
ypos = np.arange(nC)[::-1]
for yy, j in zip(ypos, order):
    c = CATS[j]; col = "#c0392b" if c.startswith("old") else ("#2c7fb8" if c in TOP else "#7fcdbb")
    ax.plot([AUCtr[:, j].min(), AUCtr[:, j].max()], [yy, yy], color=col, lw=1, alpha=0.5)
    ax.plot(AUCtr[:, j].mean(), yy, "o", color=col, ms=6); ax.plot(AUCtr_c[j], yy, "|", color="black", ms=10)
    ax.text(1.0, yy, f"n={int(Ytr[:, j].sum())}", va="center", fontsize=7.5, color="gray")
ax.set_yticks(ypos); ax.set_yticklabels([CATS[j] for j in order], fontsize=8.5)
ax.axvline(0.5, color="gray", lw=0.8, ls="--"); ax.set_xlim(0.4, 1.03); ax.set_xlabel("cross-person AUC on a NEW person (training concepts, one-vs-rest)")
ax.set_title("Which THINGS categories a linear reader can tell apart in a new person's posterior EEG\n"
             "dot = mean over 20 held-out people, line = min to max, black tick = consensus of the 20 readers; blue = THINGS category, green = combined, red = our old letters", fontsize=9)
for s_ in ["top", "right"]: ax.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(f"{HERE}/t1_brain_categories_{ts}_auc.png", dpi=130); plt.close(fig)
# 2. RDM + dendrogram
fig = plt.figure(figsize=(13, 6.2)); gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1], wspace=0.45)
ax = fig.add_subplot(gs[0, 0]); dn = dendrogram(Lk, labels=BASE, orientation="left", ax=ax, leaf_font_size=9, color_threshold=0.7 * max(Lk[:, 2]))
ax.set_xlabel("1 - correlation of mean EEG patterns"); ax.set_title(f"How the brain groups the categories (new-person patterns, 20 people)\nsplit-half reliability: people r={rel_people:.2f}, photos r={rel_half:.2f}", fontsize=9.5)
ax2 = fig.add_subplot(gs[0, 1]); lo = leaves[::-1]
im = ax2.imshow(C[np.ix_(lo, lo)], cmap="RdBu_r", vmin=-0.6, vmax=0.6)
ax2.set_xticks(range(nB)); ax2.set_xticklabels([BASE[i] for i in lo], rotation=90, fontsize=7.5); ax2.set_yticks(range(nB)); ax2.set_yticklabels([BASE[i] for i in lo], fontsize=7.5)
plt.colorbar(im, ax=ax2, fraction=0.04, label="correlation"); ax2.set_title("category x category similarity of posterior EEG patterns", fontsize=9.5)
fig.suptitle("Categories from the brain: public Alljoined data, 17 posterior channels, 0-642 ms, per-concept averages; O. Henry, Oct 2026", fontsize=10)
fig.savefig(f"{HERE}/t1_brain_categories_{ts}_rdm.png", dpi=130, bbox_inches="tight"); plt.close(fig)
# 3. test comparison
if TESTROWS:
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(TESTROWS) + 1.5)); yy = np.arange(len(TESTROWS))[::-1]
    for y_, (a, b, tra, tea, trb, teb, na, nb_) in zip(yy, TESTROWS):
        ax.plot([tea, teb], [y_, y_], color="gray", lw=1); ax.plot(tea, y_, "o", color="#c0392b"); ax.plot(teb, y_, "o", color="#2c7fb8")
        ax.text(1.0, y_, f"n {na} -> {nb_}", va="center", fontsize=7.5, color="gray")
    ax.set_yticks(yy); ax.set_yticklabels([f"{a} -> {b}" for a, b, *_ in TESTROWS], fontsize=8.5); ax.set_xlim(0.45, 1.03); ax.axvline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("test AUC on a new person, mean over 20 people (red = old letter, blue = refined category)"); ax.set_title("Refined categories vs the old letters on the 200 test images (one look, after choosing on training data)", fontsize=9)
    for s_ in ["top", "right"]: ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{HERE}/t1_brain_categories_{ts}_test.png", dpi=130); plt.close(fig)
say(f"\ndone in {time.time() - t_start:.0f} s; figures t1_brain_categories_{ts}_{{auc,rdm,test}}.png")
