#!/usr/bin/env python3
"""
Animals, the two comparison graphs Olga asked for (31.10.2026): "not pictures, graphs of the comparison where the most interesting is".
  A. Timing: the same four categories over time in the macaque's IT (monkeys N and F) and in human posterior EEG, one time axis.
  B. What "animal" is made of: the 'animal' reader's score (z over the 1654 concepts) for groups of concepts, macaque IT vs human EEG:
     land animals, birds, insects, water animals, faces and people, hair and fur items, body-shaped figures and toys, clothing, body parts,
     the rest of man-made things. Human = mean over the 20 held-out people (T1-25 scores), monkey = 10-fold CV over concepts (step 1).
    ~/muse-venv/bin/python -I tvsd_key_graphs.py
"""
import os, glob, csv, time, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ts = time.strftime("%Y%m%d_%H%M")
newest = lambda pat: sorted(f for f in glob.glob(pat) if not os.path.basename(f).startswith("._"))[-1]
LOG = open(f"{HERE}/tvsd_key_graphs_{ts}.log", "w")
def say(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
H = np.load(newest(f"{HERE}/t1_cat_tc_*.npz"), allow_pickle=False); MN = np.load(newest(f"{HERE}/tvsd_tc_monkeyN_*.npz"), allow_pickle=False); MF = np.load(newest(f"{HERE}/tvsd_tc_monkeyF_*.npz"), allow_pickle=False)
cats = list(H["cats"]); th = H["wt"]; AUCh = H["AUCp"].mean(1)
# ---- B data ----
HC = np.load(newest(f"{HERE}/t1_brain_confusions_*.npz"), allow_pickle=False); tr_con = list(HC["tr_con"]); ja = list(HC["cats"]).index("animal")
zh = HC["Ztr"][:, :, ja].mean(0); zh = (zh - zh.mean()) / zh.std()
ZM = {}
for mk in ("monkeyN", "monkeyF"):
    C = np.load(newest(f"{HERE}/tvsd_conf_{mk}_IT_2*.npz"), allow_pickle=False); assert list(C["tr_con"]) == tr_con
    z = C["Zcv"][:, list(C["cats"]).index("animal")]; ZM[mk] = (z - z.mean()) / z.std()
R = {r["uniqueID"]: r for r in csv.DictReader(open("/Volumes/Traveling/mac-backup/muse-lab/things_eeg1/concepts.tsv"), delimiter="\t")}
def split(x): return {s.strip() for s in x.split(",") if s.strip()}
top = {u: split(R[u]["Top-down Category (manual selection)"]) for u in tr_con}; bot = {u: split(R[u]["All Bottom-up Categories"]) for u in tr_con}
WATER = {"fish", "sea animal", "reptile", "amphibian", "sea creature", "shellfish", "crustacean", "mollusk", "aquatic animal", "sea life", "saltwater fish", "sea mammal", "snake", "worm", "larva", "spider", "invertebrate"}
have = lambda names: [u for u in names if u in tr_con]
FACES = have(["face", "man", "woman", "boy", "girl", "baby", "child", "person", "bride", "groom", "cowboy", "clown", "nun", "monk", "mummy", "head", "mouth", "nose", "eye", "ear", "chin", "lip", "cheek", "forehead"])
HAIR = have(["wig", "beard", "mustache", "braid", "mullet", "toupee", "ponytail", "sideburns", "hair", "eyebrow", "eyelash", "dreadlocks", "bun", "pigtail", "fur", "feather", "fleece", "wool"])
FIGS = have(["teddy_bear", "rocking_horse", "hobbyhorse", "gargoyle", "doll", "scarecrow", "mannequin", "puppet", "snowman", "statue", "gingerbread_man", "robot", "action_figure", "totem_pole", "bust", "figurine", "sphinx", "dummy", "voodoo_doll", "nutcracker", "piggy_bank"])
groups = {
    "land animals": [u for u in tr_con if "animal" in top[u] and "bird" not in top[u] and "insect" not in top[u] and not (bot[u] & WATER)],
    "birds": [u for u in tr_con if "bird" in top[u]], "insects": [u for u in tr_con if "insect" in top[u]],
    "water animals": [u for u in tr_con if "animal" in top[u] and "bird" not in top[u] and "insect" not in top[u] and (bot[u] & WATER)],
    "faces, people, heads": [u for u in FACES if "animal" not in top[u]], "hair and fur items": [u for u in HAIR if "animal" not in top[u]],
    "body-shaped figures, toys": [u for u in FIGS if "animal" not in top[u]],
    "clothing": [u for u in tr_con if "clothing" in top[u]], "body parts": [u for u in tr_con if "body part" in top[u] and u not in FACES],
}
used = set(sum(groups.values(), [])); groups["other man-made"] = [u for u in tr_con if u not in used and not (top[u] & {"animal", "bird", "insect", "food", "fruit", "vegetable", "dessert", "drink", "plant"})]
groups["food and plants"] = [u for u in tr_con if u not in used and (top[u] & {"food", "fruit", "vegetable", "dessert", "drink", "plant"})]
say("groups:", {g: len(v) for g, v in groups.items()}); say("faces:", groups["faces, people, heads"]); say("hair:", groups["hair and fur items"]); say("figures:", groups["body-shaped figures, toys"])
idx = {u: i for i, u in enumerate(tr_con)}
def stat(z, names): v = np.array([z[idx[u]] for u in names]); return np.median(v), np.percentile(v, 25), np.percentile(v, 75)
say("\n'animal' reader, median z (IQR) per group: human EEG | monkey N IT | monkey F IT")
for g, names in groups.items():
    s = [stat(zz, names) for zz in (zh, ZM["monkeyN"], ZM["monkeyF"])]; say(f"  {g:26s} n={len(names):4d}  " + "  ".join(f"{m:+.2f} ({a:+.2f}..{b:+.2f})" for m, a, b in s))

# ---- figure ----
fig = plt.figure(figsize=(19, 7.2)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.28, left=0.045, right=0.99, top=0.84, bottom=0.12)
KEY = [("food", "#d9802b"), ("body part", "#8a4ba8"), ("animal", "#c8393b"), ("bird", "#2e6fbd")]
ax = fig.add_subplot(gs[0, 0])
for c, col in KEY:
    j = cats.index(c); ax.plot(MN["centers"], MN["IT_auc"][:, j], color=col, lw=2.2, label=f"{c}, monkey N"); ax.plot(MF["centers"], MF["IT_auc"][:, j], color=col, lw=1.4, ls="--", label=f"{c}, monkey F")
ax.set_xlim(-100, 650); ax.set_ylim(0.4, 1.02); ax.axhline(0.5, color="#999", ls="--", lw=0.8); ax.axvline(0, color="#999", lw=0.8); ax.axvspan(200, 650, color="#eee", zorder=0)
ax.text(425, 0.93, "no recording\nafter 199 ms", ha="center", fontsize=9, color="#666"); ax.set_xlabel("ms after picture onset"); ax.set_ylabel("how well the category is read (AUC)")
ax.set_title("Macaque IT: everything switches on at once, 40-90 ms", loc="left", fontsize=10.5, fontweight="bold"); ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="lower right")
ax = fig.add_subplot(gs[0, 1])
for c, col in KEY: ax.plot(th, AUCh[:, cats.index(c)], color=col, lw=2.2, label=c)
ax.set_xlim(-100, 650); ax.set_ylim(0.4, 1.02); ax.axhline(0.5, color="#999", ls="--", lw=0.8); ax.axvline(0, color="#999", lw=0.8); ax.set_xlabel("ms after picture onset")
ax.set_title("Human posterior EEG: the same categories arrive in waves, 150-460 ms", loc="left", fontsize=10.5, fontweight="bold"); ax.legend(fontsize=8.5, frameon=False, loc="upper right")
for a_ in fig.axes:
    for s_ in ("top", "right"): a_.spines[s_].set_visible(False)
ax = fig.add_subplot(gs[0, 2]); G = list(groups); y = np.arange(len(G))[::-1]
for k, (zz, lab, col, off, mk) in enumerate([(zh, "human EEG (20 people)", "k", 0.22, "o"), (ZM["monkeyN"], "macaque N, IT", "#c8393b", 0, "s"), (ZM["monkeyF"], "macaque F, IT", "#e08a8a", -0.22, "D")]):
    st = np.array([stat(zz, groups[g]) for g in G]); ax.errorbar(st[:, 0], y + off, xerr=[st[:, 0] - st[:, 1], st[:, 2] - st[:, 0]], fmt=mk, color=col, ms=5, lw=1, capsize=2, label=lab)
ax.set_yticks(y); ax.set_yticklabels([f"{g} ({len(groups[g])})" for g in G], fontsize=9); ax.axvline(0, color="#999", lw=0.8); ax.set_xlabel("score of the 'animal' reader (z over all 1654 concepts; median and quartiles)")
ax.set_title("What 'animal' is made of: where the two brains' readers differ", loc="left", fontsize=10.5, fontweight="bold"); ax.legend(fontsize=8.5, frameon=False, loc="lower right")
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.suptitle("Macaque vs human on the same THINGS pictures: the two most interesting differences (TVSD, Papale et al. 2025; public Alljoined EEG; own linear readers)  O. Henry, Oct 2026", fontsize=11)
out = f"{HERE}/tvsd_key_graphs_{ts}.png"; fig.savefig(out, dpi=140, bbox_inches="tight"); say("figure", out)
