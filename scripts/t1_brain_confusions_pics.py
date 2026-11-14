#!/usr/bin/env python3
"""
T1-25 pictures (31.10.2026): where language and the eyes part ways. Uses t1_brain_confusions_<ts>.npz (per-person scores of the
T1-21 category readers on the 1654 training concepts) and the first THINGS-EEG2 photo of each concept. Nothing is recomputed.
Every "surprise" is shown only if it is stable: the odd and the even half of the 20 people rank the concept the same way.

A  t1_confusions_birds_<ts>.png     all birds and insects, the bottom and top of water and land animals, by the 'animal' reader
B  t1_confusions_in_out_{natural,made}_<ts>.png   for 8 readers: 6 deserters (own concepts scored lowest) and 6 intruders (foreign scored highest)
C  t1_confusions_routes_<ts>.png    the most frequent routes 'THINGS category -> the brain's category' among stable disagreements
D  t1_confusions_noname_<ts>.png    the 553 concepts with no THINGS category: where the brain files them
Log t1_confusions_<ts>.log lists every concept shown, with its number, so that single pictures can be named.

    ~/muse-venv/bin/python t1_brain_confusions_pics.py
"""
import os, glob, csv, datetime, shutil, collections, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); IMG = "/Volumes/Traveling/eeg2026/track1/images/train/training_images"
VAULT_FIG = os.path.expanduser("~/Documents/Obsidian Vault/Projects/Outputs/Буквы мозга — рисунки")
ts = datetime.datetime.now().strftime("%Y%m%d_%H%M")
newest = lambda pat: sorted(f for f in glob.glob(pat) if not os.path.basename(f).startswith("._"))[-1]
LOG = open(f"{HERE}/{os.environ.get('T1_CONF_TAG', 't1_confusions')}_{ts}.log", "w")
def say(*a): s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n")

NPZ = os.environ.get("T1_CONF_NPZ") or newest(f"{HERE}/t1_brain_confusions_*.npz"); TAG = os.environ.get("T1_CONF_TAG", "t1_confusions")
WHO = os.environ.get("T1_CONF_WHO", "a NEW person"); HALVES = os.environ.get("T1_CONF_HALVES", "the odd and the even half of the 20 people")
d = np.load(NPZ, allow_pickle=False); print("input", NPZ)
cats, con, Y, Ztr, Zh, AUCc = list(d["cats"]), list(d["tr_con"]), d["Ytr"] > 0, d["Ztr"], d["Zh"], d["AUCc"]
nB = 26; J = {c: cats.index(c) for c in cats}
C = {r["uniqueID"]: r for r in csv.DictReader(open("/Volumes/Traveling/mac-backup/muse-lab/things_eeg1/concepts.tsv"), delimiter="\t")}
zs = lambda M: (M - M.mean(0)) / M.std(0)
ZZ = zs(Ztr.mean(0)); ZA = zs(Ztr[0::2].mean(0)); ZB = zs(Ztr[1::2].mean(0)); RA, RB = zs(Zh[0].mean(0)), zs(Zh[1].mean(0))
rel = np.array([spearmanr(ZA[:, j], ZB[:, j])[0] for j in range(len(cats))]); rel_rep = np.array([spearmanr(RA[:, j], RB[:, j])[0] for j in range(len(cats))])
# "the brain's category" of a concept = the STRONG reader (consensus AUC >= 0.80 and a reliable concept order, r >= 0.65) with the highest z
RELMIN = float(os.environ.get("T1_CONF_RELMIN", "0.65"))
STRONG = [j for j in range(nB) if AUCc[j] >= 0.80 and rel[j] >= RELMIN]
def argtop(Z, excl=()):
    M = Z[:, :nB].copy(); M[:, [j for j in range(nB) if j not in STRONG or j in excl]] = -9; return M.argmax(1)
top, topA, topB = argtop(ZZ), argtop(ZA), argtop(ZB); stable_top = (top == topA) & (top == topB)
own = [set(np.where(Y[i, :nB])[0]) for i in range(len(con))]
SIB = {("food", "fruit"), ("food", "vegetable"), ("food", "dessert"), ("food", "drink"), ("plant", "fruit"), ("plant", "vegetable"), ("animal", "bird"),
       ("clothing", "clothing accessory"), ("tool", "kitchen tool"), ("kitchen tool", "kitchen appliance"), ("vehicle", "part of car"),
       ("furniture", "home decor"), ("container", "kitchen tool"), ("tool", "weapon"), ("tool", "office supply"), ("tool", "medical equipment"),
       ("toy", "sports equipment"), ("electronic device", "kitchen appliance"), ("container", "home decor")}
def sib(a, b): return (cats[a], cats[b]) in SIB or (cats[b], cats[a]) in SIB
say(f"readers and reliability of the concept order (Spearman, odd/even people | halves of repeats), consensus AUC:")
for j in range(len(cats)): say(f"  {cats[j]:20s} n={Y[:, j].sum():4d}  people {rel[j]:.2f}  repeats {rel_rep[j]:.2f}  AUC {AUCc[j]:.2f}" + ("  STRONG" if j in STRONG else ""))
say(f"{len(STRONG)} strong readers decide 'the brain's category': " + ", ".join(cats[j] for j in STRONG))

_cache = {}
def photo(i, size=240):
    if i in _cache: return _cache[i]
    folder = f"{IMG}/{i + 1:05d}_{con[i]}"; f = sorted(x for x in os.listdir(folder) if x.lower().endswith(".jpg") and not x.startswith("._"))[0]
    im = Image.open(f"{folder}/{f}").convert("RGB"); im.thumbnail((size, size)); bg = Image.new("RGB", (size, size), "white")
    bg.paste(im, ((size - im.width) // 2, (size - im.height) // 2)); _cache[i] = np.asarray(bg); return _cache[i]
def nm(i): return con[i].replace("_", " ")
SHORT = {"electronic device": "electronics", "sports equipment": "sports gear", "clothing accessory": "accessory", "musical instrument": "instrument",
         "medical equipment": "medical", "kitchen appliance": "kitchen appl.", "office supply": "office", "part of car": "car part"}
def sh(c): return SHORT.get(c, c)
def cell(ax, i, lines, color="#222"):
    ax.imshow(photo(i)); ax.axis("off"); ax.set_title("\n".join(lines), fontsize=7.6, color=color, pad=2.5)
def save(fig, name):
    out = f"{HERE}/{TAG}_{name}_{ts}.png"; fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    shutil.copy(out, VAULT_FIG); say("saved", out); return out
FOOT = os.environ.get("T1_CONF_FOOT", "public Alljoined EEG, THINGS-EEG2 training images, first photo of each concept; readers trained on 19 people, read in the 20th; O. Henry, Oct 2026")

# ---------- A: birds and insects on the 'animal' reader ----------
jA = J["animal"]; za = ZZ[:, jA]
grp = {"land animals": np.where(Y[:, J["land animal"]])[0], "water animals": np.where(Y[:, J["water animal"]])[0],
       "birds": np.where(Y[:, J["bird"]])[0], "insects": np.array([i for i in range(len(con)) if "insect" in C[con[i]]["Top-down Category (manual selection)"]])}
nc = 16; fig = plt.figure(figsize=(nc * 1.25, 4 * 2.05 + 1.2)); gs = fig.add_gridspec(4, nc, hspace=0.62, wspace=0.08, left=0.06, right=0.995, top=0.9, bottom=0.04)
# where else the brain would file an animal: the strongest non-animal strong reader, shown only if it beats 'animal' by 0.5 sd in the consensus and wins in both halves
EX = (jA, J["bird"]); tx, txA, txB = argtop(ZZ, EX), argtop(ZA, EX), argtop(ZB, EX)
def alt(i):
    if ZZ[i, tx[i]] - za[i] < 0.5: return ""
    return f"brain: {cats[tx[i]]}" + ("" if tx[i] == txA[i] == txB[i] else " ?")
say("\nA. 'animal' reader (z over all 1654 concepts), per group: median and every concept (-> = a stronger non-animal reader)")
for r, (g, ids) in enumerate(grp.items()):
    ids = ids[np.argsort(za[ids])]
    show = list(ids) if len(ids) <= nc else list(ids[:nc // 2]) + [None] + list(ids[-(nc // 2 - 1):])
    say(f"  {g} n={len(ids)} median {np.median(za[ids]):+.2f}: " + ", ".join(f"#{i} {con[i]} {za[i]:+.1f}" + (f" ->{alt(i)[7:]}" if alt(i) else "") for i in ids))
    fig.text(0.005, 0.9 - (r + 0.45) * (0.86 / 4), f"{g}\nn = {len(ids)}\nmedian {np.median(za[ids]):+.2f}", fontsize=10, fontweight="bold", va="center")
    for k, i in enumerate(show):
        ax = fig.add_subplot(gs[r, k])
        if i is None: ax.axis("off"); ax.text(0.5, 0.5, f"...\n{len(ids) - nc + 1}\nmore", ha="center", va="center", fontsize=9, color="#777"); continue
        extra = [alt(i)] if alt(i) else []
        cell(ax, i, [f"#{i} {nm(i)}", f"animal {za[i]:+.1f}"] + extra, color="#1a7f3c" if za[i] > 0.5 else ("#c8393b" if za[i] < -0.2 else "#555"))
fig.suptitle("The 'animal' reader in " + WHO + ": land animals, water animals, birds, insects (sorted left = least animal-like, right = most).\n"
             "Score in sd units over all 1654 concepts; 'brain: ...' = the category whose reader scores this concept highest, when it is not 'animal' (? = " + HALVES + " disagree)",
             fontsize=10.5, y=0.985)
fig.text(0.5, 0.005, FOOT, ha="center", fontsize=8, color="#777"); save(fig, "birds")

# ---------- B: deserters and intruders per reader ----------
def in_out(j, n=6):
    mem = np.where(Y[:, j])[0]; non = np.array([i for i in range(len(con)) if not Y[i, j] and not any(sib(j, k) for k in own[i])])
    qa, qb = np.percentile(ZA[mem, j], 35), np.percentile(ZB[mem, j], 35)
    des = [i for i in mem[np.argsort(ZZ[mem, j])] if ZA[i, j] < qa and ZB[i, j] < qb][:n]
    pa, pb = np.percentile(ZA[non, j], 96), np.percentile(ZB[non, j], 96)
    inn = [i for i in non[np.argsort(-ZZ[non, j])] if ZA[i, j] > pa and ZB[i, j] > pb][:n]
    return des, inn
def in_out_figure(readers, name, title):
    fig = plt.figure(figsize=(13 * 1.3, len(readers) * 2.35 + 1.3)); gs = fig.add_gridspec(len(readers), 13, hspace=0.85, wspace=0.08, left=0.075, right=0.995, top=0.905, bottom=0.03)
    fig.text(0.075 + 0.92 * 6 / 13 / 2, 0.935, "DESERTERS: its own concepts the reader scores lowest", ha="center", fontsize=11, fontweight="bold", color="#c8393b")
    fig.text(0.075 + 0.92 * (7 + 6 / 2) / 13, 0.935, "INTRUDERS: foreign concepts the reader scores highest", ha="center", fontsize=11, fontweight="bold", color="#1a7f3c")
    say(f"\nB. {name}: deserters | intruders (stable in both halves of the people)")
    for r, c in enumerate(readers):
        j = J[c]; des, inn = in_out(j)
        fig.text(0.004, 0.905 - (r + 0.5) * (0.875 / len(readers)), f"{c}\nn = {Y[:, j].sum()}\nAUC {AUCc[j]:.2f}\nstability r = {rel[j]:.2f}", fontsize=9.5, fontweight="bold", va="center")
        say(f"  {c:18s} out: " + ", ".join(f"#{i} {con[i]} {ZZ[i, j]:+.1f}" for i in des) + "  |  in: " + ", ".join(f"#{i} {con[i]} {ZZ[i, j]:+.1f} ({'/'.join(cats[k] for k in own[i]) or 'no category'})" for i in inn))
        for k, i in enumerate(des):
            cell(fig.add_subplot(gs[r, k]), i, [f"#{i} {nm(i)}", f"{c} {ZZ[i, j]:+.1f}", f"brain: {sh(cats[top[i]])}"], color="#c8393b")
        for k, i in enumerate(inn):
            cell(fig.add_subplot(gs[r, 7 + k]), i, [f"#{i} {nm(i)}", f"{c} {ZZ[i, j]:+.1f}", f"THINGS: {'/'.join(sh(cats[x]) for x in own[i]) or 'none'}"], color="#1a7f3c")
    fig.suptitle(title + "\nScore in sd units over all concepts; a concept is shown only if " + HALVES + " both put it there", fontsize=10.5, y=0.985)
    fig.text(0.5, 0.004, FOOT, ha="center", fontsize=8, color="#777"); save(fig, name)
in_out_figure(["animal", "food", "fruit", "plant"], "in_out_natural", "Natural categories: what the reader of each category refuses, and what it lets in")
in_out_figure(["body part", "clothing", "tool", "vehicle"], "in_out_made", "Body and man-made categories: what the reader of each category refuses, and what it lets in")

# ---------- C: routes THINGS -> brain ----------
# a labelled concept "changes shelf" when a strong reader of a non-sibling category beats the concept's own best reader by >= 0.5 sd,
# scores >= 1 sd there, and the same reader wins in both halves of the people
shelf = collections.defaultdict(list)
for i in range(len(con)):
    if not own[i] or top[i] in own[i] or not stable_top[i]: continue
    o = max(own[i], key=lambda k: ZZ[i, k])
    if sib(o, top[i]): continue
    margin = ZZ[i, top[i]] - ZZ[i, o]
    if margin < 0.5 or ZZ[i, top[i]] < 1.0: continue
    shelf[cats[top[i]]].append((margin, i, cats[o]))
nd = sum(len(v) for v in shelf.values()); n_lab = sum(1 for i in range(len(con)) if own[i])
say(f"\nC. labelled concepts the brain moves to another shelf: {nd} of {n_lab} (stable, margin >= 0.5 sd, score >= 1 sd); by the brain's shelf:")
order = sorted(shelf.items(), key=lambda kv: -len(kv[1]))
for b, v in order: say(f"  -> {b}: {len(v)}: " + ", ".join(f"#{i} {con[i]} (THINGS {a}) {m:+.1f}" for m, i, a in sorted(v, reverse=True)))
show = order[:10]; nc = 8
fig = plt.figure(figsize=(nc * 1.3, len(show) * 2.35 + 1.3)); gs = fig.add_gridspec(len(show), nc, hspace=0.85, wspace=0.08, left=0.14, right=0.995, top=0.91, bottom=0.03)
for r, (b, v) in enumerate(show):
    for k, (m, i, a) in enumerate(sorted(v, reverse=True)[:nc]):
        ax = fig.add_subplot(gs[r, k]); cell(ax, i, [f"#{i} {nm(i)}", f"THINGS: {sh(a)}", f"{ZZ[i, J[b]]:+.1f} vs {ZZ[i, J[a]]:+.1f}"])
        if k == 0: ax.text(-0.12, 0.5, f"the brain says:\n{b}\n{len(v)} concepts", transform=ax.transAxes, fontsize=10, fontweight="bold", va="center", ha="right")
fig.suptitle(f"Language vs the eyes: labelled concepts the brain files under another category than THINGS does ({nd} of {n_lab}; " + HALVES + " agree, margin >= 0.5 sd).\n"
             "Rows = the brain's shelf; under each photo: its THINGS category, then its score on the brain's shelf vs on the THINGS shelf (sd units)", fontsize=10.5, y=0.985)
fig.text(0.5, 0.004, FOOT, ha="center", fontsize=8, color="#777"); save(fig, "routes")

# ---------- D: concepts with no THINGS category ----------
non = [i for i in range(len(con)) if not own[i]]; st = [i for i in non if stable_top[i]]
cnt = collections.Counter(cats[top[i]] for i in st)
say(f"\nD. {len(non)} concepts without a THINGS top-down category, {len(st)} with a stable brain category; where the brain files them:")
for c, n in cnt.most_common(): say(f"  {c}: {n}: " + ", ".join(f"#{i} {con[i]} {ZZ[i, top[i]]:+.1f}" for i in sorted((i for i in st if cats[top[i]] == c), key=lambda i: -ZZ[i, top[i]])))
show = [c for c, _ in cnt.most_common(7)]; nc = 7
fig = plt.figure(figsize=(3.6 + nc * 1.3, len(show) * 2.4 + 1.3)); gs = fig.add_gridspec(len(show), nc + 3, hspace=0.95, wspace=0.08, left=0.03, right=0.995, top=0.91, bottom=0.03)
axb = fig.add_subplot(gs[:, :3]); labs = [c for c, _ in cnt.most_common()][::-1]; vals = [cnt[c] for c in labs]
axb.barh(labs, vals, color=["#2e6fbd" if c in show else "#bbb" for c in labs]); axb.set_xlabel("concepts", fontsize=9); axb.tick_params(labelsize=8.5)
for s in ("top", "right"): axb.spines[s].set_visible(False)
axb.set_title(f"{len(st)} concepts with no THINGS category:\nthe brain's choice", fontsize=10, loc="left")
for r, c in enumerate(show):
    ids = sorted((i for i in st if cats[top[i]] == c), key=lambda i: -ZZ[i, top[i]])[:nc]
    for k, i in enumerate(ids):
        ax = fig.add_subplot(gs[r, 3 + k]); cell(ax, i, [f"#{i} {nm(i)}", f"{sh(c)} {ZZ[i, top[i]]:+.1f}"])
        if k == 0: ax.text(0, 1.32, f"the brain says: {c} ({cnt[c]} concepts)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
fig.suptitle("Eyes without language: THINGS gives these concepts no high-level category at all, the brain still files them somewhere\n(the winning reader is the same in " + HALVES + "; the strongest examples per shelf)", fontsize=10.5, y=0.985)
fig.text(0.5, 0.004, FOOT, ha="center", fontsize=8, color="#777"); save(fig, "noname")
say("\nlog:", LOG.name)
