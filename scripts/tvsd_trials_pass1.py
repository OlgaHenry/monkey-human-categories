#!/usr/bin/env python3
"""
Animals step 1b (31.10.2026): ONE pass over the 58.6 GB single-trial file of TVSD monkeyN (THINGS_MUA_trials.mat, HDF5),
averaging the 1 kHz MUA into 10 ms bins so the big file never has to be read again.

  ALLMUA  (300 time x 25248 trials x 1024 channels)  float64, gzip chunks (300, 1, 26); raw channel order (needs mapping)
  ALLMAT  (6 x 25248) = [trial, train_pic, test_pic, pic_rep, ncount, day]      tb (300) = -100 ... 199 ms

Output (on the Traveling disk next to the source):
  tvsd_trials_<monkey>_10ms_<ts>.npy   (25248 trials x 30 bins x 1024 channels) float32, bin k = mean of tb in [-100+10k, -90+10k)
  tvsd_trials_<monkey>_10ms_<ts>_meta.npz  ALLMAT, tb, bin_edges, note
  progress file <out>.progress with the number of trials done (a rerun with TVSD_RESUME=<out .npy> continues from there)

    OMP_NUM_THREADS=2 nice -n 10 ~/muse-venv/bin/python -I tvsd_trials_pass1.py monkeyN
"""
import os, sys, time, h5py, numpy as np
MONKEY = sys.argv[1] if len(sys.argv) > 1 else "monkeyN"
TV = "/Volumes/Traveling/eeg2026/tvsd"; HERE = os.path.dirname(os.path.abspath(__file__)); ts = time.strftime("%Y%m%d_%H%M")
BLOCK = int(os.environ.get("TVSD_BLOCK", "128")); BIN = 10
src = f"{TV}/{MONKEY}/THINGS_MUA_trials.mat"
resume = os.environ.get("TVSD_RESUME", "")
out = resume or f"{TV}/{MONKEY}/tvsd_trials_{MONKEY}_10ms_{ts}.npy"
LOG = open(f"{HERE}/tvsd_trials_pass1_{MONKEY}_{ts}.log", "w"); t0 = time.time()
def say(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

f = h5py.File(src, "r"); D = f["ALLMUA"]; nt, ntr, nch = D.shape; tb = f["tb"][:, 0]; M = f["ALLMAT"][()]
assert nt % BIN == 0; nb = nt // BIN; edges = tb[::BIN]
say(f"{MONKEY}: ALLMUA {D.shape} chunks {D.chunks}; tb {tb[0]:.0f}..{tb[-1]:.0f} ms -> {nb} bins of {BIN} ms; block {BLOCK} trials; out {out}")
if resume and os.path.exists(out):
    Y = np.load(out, mmap_mode="r+"); done = int(open(out + ".progress").read().strip())
    say(f"resuming at trial {done}")
else:
    Y = np.lib.format.open_memmap(out, mode="w+", dtype=np.float32, shape=(ntr, nb, nch)); done = 0
    np.savez(out.replace(".npy", "_meta.npz"), ALLMAT=M, tb=tb, bin_edges=edges, names=np.array(["trial", "train_pic", "test_pic", "pic_rep", "ncount", "day"]),
             note=f"TVSD {MONKEY} single trials averaged in {BIN} ms bins; raw channel order (apply 1024chns mapping); bin k covers tb in [edges[k], edges[k]+{BIN})")
nan_total = 0; t_last = time.time(); n_last = done
for a in range(done, ntr, BLOCK):
    b = min(a + BLOCK, ntr)
    X = D[:, a:b, :]                                   # (300, n, 1024) float64, ~315 MB for 128 trials
    nn = int(np.isnan(X).sum()); nan_total += nn
    Xb = X.reshape(nb, BIN, b - a, nch)
    Z = (np.nanmean(Xb, 1) if nn else Xb.mean(1)).astype(np.float32)   # (30, n, 1024)
    Y[a:b] = Z.transpose(1, 0, 2); del X, Xb, Z
    with open(out + ".progress", "w") as pf: pf.write(str(b))
    if (b // BLOCK) % 10 == 0 or b == ntr:
        Y.flush(); now = time.time(); rate = (b - n_last) / max(now - t_last, 1e-9); t_last, n_last = now, b
        say(f"  {b:6d}/{ntr} trials  {rate:5.1f} trials/s  ETA {(ntr - b) / max(rate, 1e-9) / 60:5.1f} min  NaN so far {nan_total}  [{(now - t0) / 60:.1f} min]")
Y.flush(); del Y
say(f"done: {out}  ({os.path.getsize(out) / 1e9:.2f} GB)  NaN values seen: {nan_total}  in {(time.time() - t0) / 60:.1f} min")
