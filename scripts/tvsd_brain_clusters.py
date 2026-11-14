#!/usr/bin/env python3
"""
Animals step 1d (31.10.2026, Olga: "clustering and what Cedric proposed, on the monkeys"): label-free structure of the
macaque's concept responses, the two human recipes repeated on TVSD.
  GED (T1-23, Cedric's suggestion): directions along which the odd-photo and even-photo means of the 1854 concepts AGREE,
      against directions along which they differ; fit on 1200 of the 1654 human-training concepts, judged on the other 454
      (split-half r per component, RDM reliability with k components, a null with shuffled concepts). Then what each
      component responds to, and Ward clusters in the first K components against the three human kusts (T1-21) and
      against the human GED clusters (T1-23) on the same concepts.
  Plain clusters (T1-03): cross-validated concept x concept similarity (odd half of concept i vs even half of concept j),
      average linkage, k = 3..8, reliability = clusters from the odd half alone vs the even half alone.
Features per area: channels with oracle > 0.2 x four 50-ms bins (0-200 ms), from tvsd_concept_tc_<monkey>_*.npz
(array channel order, authors' normalization), z-scored per feature over concepts.
Hypotheses HG1-HG4 written before computing in the ideas file (vault). Outputs tvsd_clu_<monkey>_<ts>.{log,npz,png}, sheets.

    OMP_NUM_THREADS=2 nice -n 10 ~/muse-venv/bin/python -I tvsd_brain_clusters.py monkeyN
"""
import os, sys, csv, glob, time, numpy as np
from scipy import linalg, stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from PIL import Image, ImageDraw, ImageFont
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
MONKEY = sys.argv[1] if len(sys.argv) > 1 else "monkeyN"
TV = "/Volumes/Traveling/eeg2026/tvsd"; HERE = os.path.dirname(os.path.abspath(__file__)); ts = time.strftime("%Y%m%d_%H%M"); t0 = time.time()
IMG = "/Volumes/Traveling/eeg2026/track1/images/train/training_images"
LOG = open(f"{HERE}/tvsd_clu_{MONKEY}_{ts}.log", "w")
def say(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
newest = lambda pat: sorted(f for f in glob.glob(pat) if not os.path.basename(f).startswith("._"))[-1]
K = 7; NFIT = 1200; SHRINK = 0.1

# ---- human side: T1-23 (GED clusters, kusts) on the 1654 training concepts ----
HG = np.load(newest(f"{HERE}/t1_brain_ged_*.npz"), allow_pickle=False)
tr_con = list(HG["tr_con"]); n = len(tr_con); assert n == 1654
kust = np.array([str(x) for x in HG["kust"]]); h_lab3, h_lab8 = HG["lab3"], HG["lab8"]; lab_ok = kust != "none"
R = {r["uniqueID"]: r for r in csv.DictReader(open("/Volumes/Traveling/mac-backup/muse-lab/things_eeg1/concepts.tsv"), delimiter="\t")}
def split(x): return {s.strip() for s in x.split(",") if s.strip()}
top = {u: split(R[u]["Top-down Category (manual selection)"]) for u in R}
TOP = ["animal", "bird", "insect", "food", "fruit", "vegetable", "dessert", "drink", "plant", "clothing", "clothing accessory", "body part",
       "vehicle", "part of car", "furniture", "home decor", "container", "tool", "kitchen tool", "kitchen appliance", "electronic device",
       "sports equipment", "musical instrument", "weapon", "toy", "office supply", "medical equipment"]
M = {c: np.array([c in top[u] for u in tr_con]) for c in TOP}; CATS = [c for c in TOP if M[c].sum() >= 15]
kn = ["natural", "human body", "man-made", "none"]

# ---- monkey features ----
T = np.load(newest(f"{TV}/{MONKEY}/tvsd_concept_tc_{MONKEY}_*.npz"), allow_pickle=False)
cons = list(T["cons"]); idx = np.array([cons.index(u) for u in tr_con]); edges = T["bin_edges"]; oracle = T["oracle"]
areas = list(T["areas"]); lo_hi = {a: (int(T["area_lo"][i]), int(T["area_hi"][i])) for i, a in enumerate(areas)}
BINS = [(0, 50), (50, 100), (100, 150), (150, 200)]; bsel = [np.where((edges >= a) & (edges < b))[0] for a, b in BINS]
def feats(Mx, ch):
    X = Mx[idx][:, :, ch]                                              # (n, 30, nch)
    return np.stack([X[:, b, :].mean(1) for b in bsel], 1).reshape(n, -1).astype(np.float64)   # (n, 4*nch), bin-major
def zf(X, m=None, s=None):
    if m is None: m, s = X.mean(0), X.std(0) + 1e-9
    return (X - m) / s, m, s
def rdm_vec(X):
    Z = X - X.mean(1, keepdims=True); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12; D = 1 - Z @ Z.T
    return D[np.triu_indices(len(X), 1)]
def ged(R1, R2, shrink):
    m1, m2 = R1.mean(0), R2.mean(0); A, B = R1 - m1, R2 - m2
    S = (A.T @ B + B.T @ A) / (2 * len(A)); D = A - B; W = D.T @ D / (2 * len(A))
    W = (1 - shrink) * W + shrink * np.trace(W) / len(W) * np.eye(len(W))
    ev, V = linalg.eigh(S, W); return V[:, ::-1], ev[::-1], m1, m2
def ward(X, k): return fcluster(linkage(X, "ward"), k, "maxclust")
def pcs(X, npc=30):
    Xc = X - X.mean(0); U, s, _ = np.linalg.svd(Xc, full_matrices=False); return U[:, :npc] * s[:npc]
def avg_clusters(S, k):
    Dm = 1 - S; np.fill_diagonal(Dm, 0); Dm = (Dm + Dm.T) / 2; Dm -= min(0, Dm.min()); np.fill_diagonal(Dm, 0)
    return fcluster(linkage(squareform(Dm, checks=False), "average"), k, "maxclust")
def xsim(A, B):
    A = A - A.mean(0); B = B - B.mean(0)                               # remove the response common to all concepts (as T1-03)
    A = (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-9); B = (B - B.mean(1, keepdims=True)) / (B.std(1, keepdims=True) + 1e-9)
    S = A @ B.T / A.shape[1]; return (S + S.T) / 2
def enriched(mask, top3=3):
    return sorted(((c, M[c][mask].mean() / max(M[c].mean(), 1e-9)) for c in TOP if M[c][mask].sum() >= 5), key=lambda x: -x[1])[:top3]

rng0 = np.random.default_rng(0); perm = rng0.permutation(n); fit, held = perm[:NFIT], perm[NFIT:]
OUT = {}; RES = {}
for a in areas:
    lo, hi = lo_hi[a]; ch = np.where(oracle[lo:hi] > 0.2)[0] + lo; nch = len(ch)
    Fa, Fo, Fe = feats(T["M_all"], ch), feats(T["M_odd"], ch), feats(T["M_even"], ch)
    Fa, ma_, sa_ = zf(Fa); Fo, _, _ = zf(Fo); Fe, _, _ = zf(Fe); d = Fa.shape[1]
    say(f"\n===== {a}: {nch} channels x 4 bins = {d} features  [{time.time() - t0:.0f} s]")
    # ---- GED on odd / even photos ----
    V, ev, m1, m2 = ged(Fo[fit], Fe[fit], SHRINK)
    B1, B2 = (Fo[held] - m1) @ V, (Fe[held] - m2) @ V
    r_held = np.array([np.corrcoef(B1[:, k], B2[:, k])[0, 1] for k in range(40)])
    rel = {k: stats.spearmanr(rdm_vec(B1[:, :k]), rdm_vec(B2[:, :k])).statistic for k in (3, 5, 7, 10, 20, 40)}
    rel_raw = stats.spearmanr(rdm_vec(Fo[held] - m1), rdm_vec(Fe[held] - m2)).statistic
    rng = np.random.default_rng(1); Fes = Fe[rng.permutation(n)]; Vn, _, mn1, mn2 = ged(Fo[fit], Fes[fit], SHRINK)
    N1, N2 = (Fo[held] - mn1) @ Vn, (Fes[held] - mn2) @ Vn; r_null = np.array([np.corrcoef(N1[:, k], N2[:, k])[0, 1] for k in range(40)])
    thr = max(0.2, r_null.max() + 0.05); n_rel = int((r_held[:40] > thr).sum())
    say(f"GED: held-out split-half r per component: {r_held[:15].round(2)}"); say(f"     null: max {r_null.max():.2f}; components above the null (r > {thr:.2f}): {n_rel} of 40")
    say("     held-out RDM split-half (Spearman): " + ", ".join(f"{k} comps {v:.2f}" for k, v in rel.items()) + f"; raw features {rel_raw:.2f}")
    # component scores (all photos), forward pattern, what they respond to
    ma = (m1 + m2) / 2; Sc = (Fa - ma) @ V[:, :K]; mu, sg = Sc.mean(0), Sc.std(0) + 1e-9; Sc = (Sc - mu) / sg
    S1 = ((Fo - m1) @ V[:, :K] - mu) / sg; S2 = ((Fe - m2) @ V[:, :K] - mu) / sg
    Xc = Fa - ma; PAT = (Xc.T @ Xc / n) @ V[:, :K]; tprof = np.abs(PAT).reshape(4, nch, K).sum(1); tprof /= tprof.sum(0, keepdims=True)
    AUC = np.zeros((K, len(CATS))); desc = []
    for k in range(K):
        s = Sc[:, k]
        for j, c in enumerate(CATS): AUC[k, j] = roc_auc_score(M[c], s)
        o = np.argsort(s); lo_, hi_ = [tr_con[i] for i in o[:10]], [tr_con[i] for i in o[-10:][::-1]]
        oc = np.argsort(AUC[k]); pos = [(CATS[j], AUC[k, j]) for j in oc[-3:][::-1]]; neg = [(CATS[j], AUC[k, j]) for j in oc[:3]]
        pk = BINS[int(np.argmax(tprof[:, k]))]
        say(f"  comp {k + 1}: held-out r {r_held[k]:.2f}; weight by bin {tprof[:, k].round(2)} (peak {pk[0]}-{pk[1]} ms); high: " + ", ".join(hi_) + "; low: " + ", ".join(lo_))
        say(f"          categories high: " + ", ".join(f"{c} {v:.2f}" for c, v in pos) + "; low: " + ", ".join(f"{c} {v:.2f}" for c, v in neg))
        desc.append((hi_, lo_, pos, neg, pk))
    # ---- clusters in GED space, raw space, and T1-03 cross-validated similarity ----
    say("clusters:")
    lab = {}; lab_raw = {}; lab_sim = {}; Ssim = xsim(Fo, Fe); So, Se = xsim(Fo, Fo), xsim(Fe, Fe)
    for k in (3, 4, 6, 8):
        lab[k] = ward(Sc, k); l1, l2 = ward(S1, k), ward(S2, k)
        lab_raw[k] = ward(pcs(Fa), k); r1, r2 = ward(pcs(Fo), k), ward(pcs(Fe), k)
        lab_sim[k] = avg_clusters(Ssim, k); s1, s2 = avg_clusters(So, k), avg_clusters(Se, k)
        hl = h_lab3 if k == 3 else h_lab8 if k == 8 else None
        say(f"  k={k}: GED-space halves ARI {adjusted_rand_score(l1, l2):.2f} | raw-space halves ARI {adjusted_rand_score(r1, r2):.2f} | T1-03 similarity halves ARI {adjusted_rand_score(s1, s2):.2f} | "
            f"GED vs raw {adjusted_rand_score(lab[k], lab_raw[k]):.2f}, GED vs T1-03 {adjusted_rand_score(lab[k], lab_sim[k]):.2f} | "
            f"vs human kusts: GED {adjusted_rand_score(lab[k][lab_ok], kust[lab_ok]):.2f}, raw {adjusted_rand_score(lab_raw[k][lab_ok], kust[lab_ok]):.2f}, T1-03 {adjusted_rand_score(lab_sim[k][lab_ok], kust[lab_ok]):.2f}"
            + (f" | vs HUMAN GED clusters k={k}: GED {adjusted_rand_score(lab[k], hl):.2f}, T1-03 {adjusted_rand_score(lab_sim[k], hl):.2f}" if hl is not None else ""))
    for k in (3, 8):
        say(f"  composition at k={k} (columns {kn}):")
        for g in range(1, k + 1):
            m = lab[k] == g; cen = Sc[m].mean(0); near = np.argsort(np.linalg.norm(Sc[m] - cen, axis=1))[:10]
            say(f"    cluster {g} n={m.sum():4d} {[int((kust[m] == q).sum()) for q in kn]}  enriched: " + ", ".join(f"{c} x{e:.1f}" for c, e in enriched(m)) + " | " + ", ".join(np.array(tr_con)[m][near]))
    # human k=3 clusters vs monkey k=3: cross-table
    CT = np.array([[int(((lab[3] == g) & (h_lab3 == h)).sum()) for h in (1, 2, 3)] for g in (1, 2, 3)]); say(f"  cross-table monkey k=3 (rows) x human GED k=3 (cols):\n{CT}")
    RES[a] = dict(r_held=r_held, r_null=r_null, rel=rel, rel_raw=rel_raw, n_rel=n_rel, Sc=Sc, desc=desc, AUC=AUC, lab=lab, lab_raw=lab_raw, lab_sim=lab_sim, tprof=tprof, nch=nch)
    OUT.update({f"{a}_r_held": r_held, f"{a}_r_null": r_null, f"{a}_rel_k": np.array(list(rel.values())), f"{a}_rel_raw": rel_raw, f"{a}_Sc": Sc.astype(np.float32),
                f"{a}_AUC": AUC, f"{a}_tprof": tprof, **{f"{a}_lab{k}": lab[k] for k in lab}, **{f"{a}_sim{k}": lab_sim[k] for k in lab_sim}, f"{a}_nch": nch})
# ---- the other monkey, if done ----
oth = "monkeyF" if MONKEY == "monkeyN" else "monkeyN"; fo = sorted(glob.glob(f"{HERE}/tvsd_clu_{oth}_*.npz"))
if fo:
    O = np.load(fo[-1], allow_pickle=False); say(f"\nagreement with {oth} ({os.path.basename(fo[-1])}):")
    for a in areas:
        for k in (3, 8): say(f"  {a} k={k}: GED clusters ARI {adjusted_rand_score(RES[a]['lab'][k], O[f'{a}_lab{k}']):.2f}, T1-03 clusters ARI {adjusted_rand_score(RES[a]['lab_sim'][k], O[f'{a}_sim{k}']):.2f}")
np.savez_compressed(f"{HERE}/tvsd_clu_{MONKEY}_{ts}.npz", cats=np.array(CATS), tr_con=np.array(tr_con), kust=kust, areas=np.array(areas), bins=np.array(BINS), **OUT,
                    note=f"TVSD {MONKEY}: GED (odd/even photos) and T1-03 clusters per area; features = good channels x 4 bins of 50 ms, 0-200 ms; fit {NFIT} / held-out {n - NFIT} concepts")

# ---- figure 1: reliability + components (IT) + k=3 composition ----
colA = {"V1": "#2e6fbd", "V4": "#d9802b", "IT": "#c8393b"}
fig = plt.figure(figsize=(20, 11)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.25], hspace=0.42, wspace=0.25, left=0.05, right=0.99, top=0.91, bottom=0.05)
ax = fig.add_subplot(gs[0, 0]); x = np.arange(1, 21)
for i, a in enumerate(areas): ax.bar(x + (i - 1) * 0.27, RES[a]["r_held"][:20], 0.27, color=colA[a], label=f"{a} ({RES[a]['n_rel']} above the null)")
ax.plot(x, HG["r_held"][:20], "k.--", lw=1, label="human EEG (T1-23)"); ax.plot(x, np.maximum.reduce([RES[a]["r_null"][:20] for a in areas]), color="#999", ls=":", label="null (max over areas)")
ax.set_xticks(x); ax.set_xlabel("GED component"); ax.set_ylabel("split-half r, 454 held-out concepts"); ax.set_ylim(-0.1, 1); ax.legend(fontsize=8, frameon=False)
ax.set_title("How many label-free components repeat across the photo halves?", loc="left", fontsize=10, fontweight="bold")
ax = fig.add_subplot(gs[0, 1]); ks = [3, 5, 7, 10, 20, 40]
for a in areas: ax.plot(ks, [RES[a]["rel"][k] for k in ks], "o-", color=colA[a], label=f"{a} (raw features {RES[a]['rel_raw']:.2f})")
ax.plot(ks, HG["rel_k"], "k.--", label=f"human EEG (raw {float(HG['rel_raw']):.2f})"); ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks)
ax.set_xlabel("components kept"); ax.set_ylabel("RDM split-half reliability (Spearman)"); ax.set_ylim(0, 1); ax.legend(fontsize=8, frameon=False)
ax.set_title("Reliability of the concept x concept matrix", loc="left", fontsize=10, fontweight="bold")
ax = fig.add_subplot(gs[0, 2]); labels = ["human EEG"] + [f"monkey {a}" for a in areas]; vals3 = [adjusted_rand_score(h_lab3[lab_ok], kust[lab_ok])] + [adjusted_rand_score(RES[a]["lab"][3][lab_ok], kust[lab_ok]) for a in areas]
vals8 = [adjusted_rand_score(h_lab8[lab_ok], kust[lab_ok])] + [adjusted_rand_score(RES[a]["lab"][8][lab_ok], kust[lab_ok]) for a in areas]
valsH = [np.nan] + [adjusted_rand_score(RES[a]["lab"][8], h_lab8) for a in areas]
xx = np.arange(len(labels)); ax.bar(xx - 0.27, vals3, 0.27, color="#777", label="k=3 vs the three human kusts"); ax.bar(xx, vals8, 0.27, color="#bbb", label="k=8 vs the three kusts")
ax.bar(xx + 0.27, valsH, 0.27, color="#c8393b", label="k=8 vs the human GED clusters"); ax.set_xticks(xx); ax.set_xticklabels(labels); ax.set_ylabel("adjusted Rand index"); ax.legend(fontsize=8, frameon=False)
ax.set_title("Do the label-free clusters agree with the human ones?", loc="left", fontsize=10, fontweight="bold")
for s_ in ("top", "right"): pass
ax = fig.add_subplot(gs[1, :]); ax.axis("off"); a = "IT"; y = 1.0
for k in range(K):
    hi_, lo_, pos, neg, pk = RES[a]["desc"][k]
    ax.text(0, y, f"IT component {k + 1}  (held-out r {RES[a]['r_held'][k]:.2f}, strongest {pk[0]}-{pk[1]} ms)", fontsize=9.5, fontweight="bold", va="top", transform=ax.transAxes)
    ax.text(0.02, y - 0.045, "high: " + ", ".join(w.replace("_", " ") for w in hi_) + "   |   " + ", ".join(f"{c} {v:.2f}" for c, v in pos), fontsize=8.5, color="#a03030", va="top", transform=ax.transAxes)
    ax.text(0.02, y - 0.085, "low:  " + ", ".join(w.replace("_", " ") for w in lo_) + "   |   " + ", ".join(f"{c} {v:.2f}" for c, v in neg), fontsize=8.5, color="#2b4ca3", va="top", transform=ax.transAxes)
    y -= 0.14
fig.suptitle(f"Label-free structure of the macaque's concept responses (TVSD {MONKEY}, good channels x 50-ms bins 0-200 ms, odd vs even photos) next to human EEG (T1-23);  O. Henry, Oct 2026", fontsize=11)
out = f"{HERE}/tvsd_clu_{MONKEY}_{ts}.png"; fig.savefig(out, dpi=130, bbox_inches="tight"); say("figure", out)

# ---- figure 2: picture sheet of the IT clusters at k = 8 (14 concepts nearest the cluster centre) ----
f1 = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20); f2 = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
def thumb(i, size=100):
    folder = f"{IMG}/{i + 1:05d}_{tr_con[i]}"; f = sorted(x for x in os.listdir(folder) if x.lower().endswith(".jpg") and not x.startswith("._"))[0]
    im = Image.open(f"{folder}/{f}").convert("RGB"); im.thumbnail((size, size)); bg = Image.new("RGB", (size, size), "white"); bg.paste(im, ((size - im.width) // 2, (size - im.height) // 2)); return bg
for a in ("IT", "V1"):
    L8 = RES[a]["lab"][8]; Sc = RES[a]["Sc"]; W = 14; T_ = 100; H = 8 * (T_ + 46) + 50
    im = Image.new("RGB", (W * T_ + 30, H), "white"); dr = ImageDraw.Draw(im)
    dr.text((10, 8), f"Macaque {MONKEY} {a}: 8 label-free clusters of the 1654 concepts (GED space, Ward); the 14 concepts nearest each cluster centre", fill="black", font=f1); y = 42
    for g in sorted(range(1, 9), key=lambda g: -(L8 == g).sum()):
        m = np.where(L8 == g)[0]; cen = Sc[m].mean(0); near = m[np.argsort(np.linalg.norm(Sc[m] - cen, axis=1))[:W]]
        comp = {q: int((kust[m] == q).sum()) for q in kn}
        dr.text((10, y), f"cluster {g}: {len(m)} concepts; natural {comp['natural']}, human body {comp['human body']}, man-made {comp['man-made']}, no label {comp['none']}; enriched: " +
                ", ".join(f"{c} x{e:.1f}" for c, e in enriched(m)), fill="#b03030", font=f2); y += 20
        for j, i in enumerate(near): im.paste(thumb(i, T_ - 4), (10 + j * T_, y)); dr.text((10 + j * T_, y + T_ - 4 - 12), tr_con[i].replace("_", " ")[:16], fill="black", font=f2)
        y += T_ + 26
    im.save(f"{HERE}/tvsd_clu_{MONKEY}_{a}_k8_sheet_{ts}.png"); say(f"sheet tvsd_clu_{MONKEY}_{a}_k8_sheet_{ts}.png")
say(f"done in {time.time() - t0:.0f} s")
