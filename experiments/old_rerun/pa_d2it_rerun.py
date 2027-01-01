"""Same code as pa_d2it_rerun_and_detector_test.ipynb, for running without Jupyter.
Usage: PA_ROOT=/path/to/pa_d2it python pa_d2it_rerun.py   (add PA_SMOKE=1 for a quick test)"""
import matplotlib; matplotlib.use("Agg")
# ---- 1. Setup ----------------------------------------------------------
import os
SMOKE = os.environ.get("PA_SMOKE") == "1"   # True = quick pipeline test; its numbers are meaningless

import sys, json, time, math, gc, zipfile, subprocess, importlib.util
if importlib.util.find_spec("diffusers") is None:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "diffusers<0.40"], check=True)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy import stats

ROOT = os.environ.get("PA_ROOT")
if ROOT is None:
    try: from google.colab import drive
    except ImportError: raise SystemExit("Not on Colab: set PA_ROOT to your pa_d2it folder first.")
    drive.mount("/content/drive")
    ROOT = "/content/drive/MyDrive/pa_d2it"
ROOT = os.path.expanduser(ROOT)
OUT = f"{ROOT}/rerun_v3" + ("_smoke" if SMOKE else "")
for d in ("ckpt", "logs", "det", "figs"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)

dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cpu" and not SMOKE: raise RuntimeError("No GPU found.")
BF16  = dev == "cpu" or torch.cuda.is_bf16_supported(including_emulation=False)
DTYPE = torch.bfloat16 if BF16 else torch.float16
amp   = lambda: torch.autocast(dev, DTYPE)
print("device:", torch.cuda.get_device_name(0) if dev == "cuda" else "CPU", "|", DTYPE)

SEEDS = (0, 1, 2)
STEPS = 60 if SMOKE else 6000          # Part A, same as the original study
N_GEN = 16 if SMOKE else 500           # Part B, validation layouts per model
DDIM  = 4  if SMOKE else 50

def save_atomic(obj, path):
    "Write to a temporary file, then rename, so a disconnect cannot leave a broken file."
    torch.save(obj, path + ".tmp"); os.replace(path + ".tmp", path)
def dump_json(obj, path):
    with open(path + ".tmp", "w") as f: json.dump(obj, f)
    os.replace(path + ".tmp", path)

# ---- 2. Load the native-crop caches (read only) ------------------------
D   = f"{ROOT}/data"
TAG = "crop_256x512_t2v1"
FILES = dict(images=f"{D}/crops_u8_256x512_t2v1.npy", layout=f"{D}/{TAG}_layout_r0.25.npz",
             latents=f"{D}/{TAG}_latents.npz", masks=f"{D}/{TAG}_exact_masks.npz",
             grains=f"{D}/{TAG}_grain_b32_k128.npz", synth=f"{D}/{TAG}_synthetic_grain_k128.npz")
missing = [p for p in FILES.values() if not os.path.exists(p)]
assert not missing, ("Missing files:\n  " + "\n  ".join(missing) + "\nThese come from PA_D2IT_PROJECT_WITH_DEMO.ipynb "
                     "(native-crop cache cell and block/scatter cell). Check that this is the right Drive account or folder.")
CKPTS = [f"{ROOT}/v2/checkpoints/p2_{a}_sd{s}_s006000_ema.pt" for s in SEEDS for a in
         ("dit_s_layout", "pa_d2it_s", "d2it_s", "random_s", "block_s", "scatter_s", "oracle_s")]
no_ck = [p for p in CKPTS if not os.path.exists(p)]
print(f"Phase 2 checkpoints found: {len(CKPTS)-len(no_ck)} of {len(CKPTS)}"
      + ("" if not no_ck else "  <- Part A can still run, but Part B needs all of them"))

IMG_H, IMG_W, LH, LW, GH, GW = 256, 512, 32, 64, 16, 32
VAE_SCALE, T_STEPS, EVAL_T = 0.18215, 1000, (20, 50, 100, 200)

IMGS = np.load(FILES["images"], mmap_mode="r")
lay  = dict(np.load(FILES["layout"], allow_pickle=False))
_l   = np.load(FILES["latents"])
LM, LS = (torch.from_numpy(_l[k]).to(dev) for k in ("mean", "std"))     # [N, 2, 4, 32, 64]
_m   = np.load(FILES["masks"])
VRU, VEH = (torch.from_numpy(_m[k].astype(np.float32)).to(dev) for k in ("vru", "veh"))
off  = lay["offsets"]; N = len(off) - 1
assert len(IMGS) == N == len(LM) == len(VRU), "cache lengths differ"
assert LM.shape[1] == 2, "latent cache should hold the normal and the flipped version"

# ragged boxes -> padded tensors; coordinates in [0, 1]
MAX_B = int(np.diff(off).max())
box = np.zeros((N, MAX_B, 4), np.float32); cls = np.zeros((N, MAX_B), np.int64)
imp = np.zeros((N, MAX_B), np.float32);    msk = np.zeros((N, MAX_B), np.float32)
for k in range(N):
    a, b = off[k], off[k+1]; n = b - a
    box[k, :n] = lay["boxes"][a:b] / np.array([IMG_W, IMG_H, IMG_W, IMG_H], np.float32)
    cls[k, :n] = lay["clsid"][a:b]; imp[k, :n] = lay["imps"][a:b]; msk[k, :n] = 1
BOX, CLS, IMP, MSK = (torch.from_numpy(x).to(dev) for x in (box, cls, imp, msk))
IDX = {s: torch.from_numpy(np.where(lay["split"] == s)[0]).to(dev) for s in ("train", "val")}
CLASS_NAMES = ["<pad>", "person", "rider", "car", "truck", "bus", "train", "motorcycle",
               "bicycle", "caravan", "trailer"]
print(f"{N} crops | train {len(IDX['train'])} | val {len(IDX['val'])} | max boxes {MAX_B}")

betas = torch.linspace(1e-4, 2e-2, T_STEPS, dtype=torch.float64)
ABAR  = torch.cumprod(1 - betas, 0).float().to(dev)
def q_sample(z0, t, eps):
    return ABAR[t].sqrt()[:, None, None, None]*z0 + (1-ABAR[t]).sqrt()[:, None, None, None]*eps
def latent(ids, fl, gen):
    mu, sd = LM[ids, fl].float(), LS[ids, fl].float()
    return (mu + sd*torch.randn(sd.shape, generator=gen, device=dev)) * VAE_SCALE

# ---- 3. Weight maps, and a check that flips now line up ----------------
K_LAT = LH*LW // 4                       # 25% of latent positions = 512
MAPS  = f"{OUT}/logs/weight_maps.npz"

def importance_score(k):
    "VRU 1.0, vehicle 0.6, painted with max, as in the original study."
    m = np.zeros((LH, LW), np.float32)
    for (x0, y0, x1, y1), c in zip(box[k], cls[k]):
        w = 1.0 if c in (1, 2) else 0.6 if 3 <= c <= 8 else 0.0
        if w == 0 or x1 <= x0 or y1 <= y0: continue
        i0, i1 = int(y0*LH), max(int(y0*LH)+1, math.ceil(y1*LH))
        j0, j1 = int(x0*LW), max(int(x0*LW)+1, math.ceil(x1*LW))
        m[i0:i1, j0:j1] = np.maximum(m[i0:i1, j0:j1], w)
    return m
def entropy_score(k, bins=32):
    g = np.asarray(IMGS[k]).astype(np.float32) @ np.array([.299, .587, .114], np.float32)
    q = (g.reshape(LH, 8, LW, 8).transpose(0, 2, 1, 3).reshape(LH*LW, 64) / (256/bins)).astype(int).clip(0, bins-1)
    cnt = np.zeros((LH*LW, bins)); np.add.at(cnt, (np.arange(LH*LW)[:, None], q), 1)
    p = cnt / 64
    return -(p*np.log2(np.where(p > 0, p, 1))).sum(1).reshape(LH, LW)
def topk(score):
    "Exactly K_LAT positions. Ties are broken in raster order."
    m = np.zeros(LH*LW, bool); m[np.argsort(-score.ravel(), kind="stable")[:K_LAT]] = True
    return m.reshape(LH, LW)

if os.path.exists(MAPS):
    _w = dict(np.load(MAPS))
else:
    t0 = time.time(); rng = np.random.default_rng(0)
    _w = dict(importance=np.stack([topk(importance_score(k)) for k in range(N)]),
              entropy=np.stack([topk(entropy_score(k)) for k in range(N)]),
              random=np.stack([topk(rng.random((LH, LW))) for k in range(N)]))
    np.savez_compressed(MAPS, **_w); print(f"weight maps built in {time.time()-t0:.0f}s")
WMAP = {k: torch.from_numpy(v).to(dev) for k, v in _w.items()}
vb = VRU[IDX["val"]] > 0
for k, m in WMAP.items():
    assert (m.flatten(1).sum(1) == K_LAT).all()
    print(f"  {k:11s} covers {(m[IDX['val']] & vb).sum()/vb.sum():.1%} of validation VRU positions")

def flip_boxes(b, m, fl):
    "Mirror boxes where fl is 1: x0' = 1 - x1, x1' = 1 - x0. Padding stays zero."
    f = torch.stack([1-b[..., 2], b[..., 1], 1-b[..., 0], b[..., 3]], -1) * m[..., None]
    return torch.where(fl.bool()[:, None, None], f, b)
def flip_map(m, fl):
    return torch.where(fl.bool()[:, None, None], m.flip(-1), m)

# Check 1: latent index 1 really is the mirrored image.
i  = IDX["train"][:64]; a, b_ = LM[i, 0].float(), LM[i, 1].float()
same, mirrored = (a-b_).abs().mean().item(), (a.flip(-1)-b_).abs().mean().item()
assert mirrored < same, "latent index 1 is not the flipped image"
# Check 2: masks drawn from flipped boxes equal flipped masks drawn from boxes.
def raster(b, m):
    ys = (torch.arange(LH, device=dev)+.5)/LH; xs = (torch.arange(LW, device=dev)+.5)/LW
    iy = (ys[None, None] > b[..., 1:2]) & (ys[None, None] < b[..., 3:4])
    ix = (xs[None, None] > b[..., 0:1]) & (xs[None, None] < b[..., 2:3])
    return ((iy[..., None] & ix[:, :, None]) & m.bool()[..., None, None]).any(1)
one = torch.ones(len(i), dtype=torch.long, device=dev)
r0, r1 = raster(BOX[i], MSK[i]).flip(-1), raster(flip_boxes(BOX[i], MSK[i], one), MSK[i])
assert (r0 != r1).float().mean() < 1e-3, "flipped boxes do not match flipped masks"
print("  flip checks passed: latents, boxes and maps are mirrored together")

k = int(i[VRU[i].flatten(1).sum(1).argmax()]); im = np.asarray(IMGS[k])[:, ::-1]
fig, ax = plt.subplots(1, 2, figsize=(11, 3))
for a_, bx, wm, t in ((ax[0], BOX[k], WMAP["importance"][k], "Original code: mirrored image, unmirrored boxes and weights"),
                      (ax[1], flip_boxes(BOX[k:k+1], MSK[k:k+1], one[:1])[0], WMAP["importance"][k].flip(-1), "Fixed: everything mirrored")):
    up = np.kron(wm.cpu().numpy(), np.ones((8, 8)))[..., None]
    a_.imshow((im*(1-.4*up) + 255*.4*up*np.array([.15, .5, .9])).astype(np.uint8)); a_.set_title(t, fontsize=9); a_.axis("off")
    for (x0, y0, x1, y1), c in zip(bx.cpu().numpy(), cls[k]):
        if c in (1, 2): a_.add_patch(plt.Rectangle((x0*IMG_W, y0*IMG_H), (x1-x0)*IMG_W, (y1-y0)*IMG_H, fill=False, ec="orange"))
plt.tight_layout(); plt.savefig(f"{OUT}/figs/flip_check.png", dpi=150); plt.show()

# ---- 4. Model (same as the original study) and training loop -----------
def t_embed(t, dim):
    h = dim//2; f = torch.exp(-math.log(10000)*torch.arange(h, device=t.device).float()/h)
    a = t.float()[:, None]*f[None]; return torch.cat([a.cos(), a.sin()], -1)

class SmallLayoutEnc(nn.Module):
    def __init__(self, d, n_cls=16, n_freq=8):
        super().__init__()
        self.cls = nn.Embedding(n_cls, d)
        self.pos = nn.Sequential(nn.Linear(8*n_freq, d), nn.SiLU(), nn.Linear(d, d))
        self.register_buffer("fq", 2.0**torch.arange(n_freq).float()*math.pi)
        self.null = nn.Parameter(torch.randn(1, 1, d)*.02)
    def forward(self, b, c):
        a = b[..., None]*self.fq
        tok = self.cls(c) + self.pos(torch.cat([a.sin(), a.cos()], -1).flatten(-2))
        return torch.cat([self.null.expand(len(b), -1, -1), tok*(c > 0).float()[..., None]], 1)

class SmallBlock(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.n2, self.n3 = (nn.LayerNorm(d, elementwise_affine=False) for _ in range(3))
        self.sa = nn.MultiheadAttention(d, h, batch_first=True); self.ca = nn.MultiheadAttention(d, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6*d))
        nn.init.zeros_(self.ada[-1].weight); nn.init.zeros_(self.ada[-1].bias)
        self.g_ca = nn.Parameter(torch.zeros(1))
    def forward(self, x, c, ctx):
        s1, b1, g1, s2, b2, g2 = self.ada(c)[:, None].chunk(6, -1)
        h = self.n1(x)*(1+s1)+b1; x = x + g1*self.sa(h, h, h, need_weights=False)[0]
        x = x + self.g_ca*self.ca(self.n2(x), ctx, ctx, need_weights=False)[0]
        return x + g2*self.mlp(self.n3(x)*(1+s2)+b2)

class SmallDiT(nn.Module):
    def __init__(self, d=192, depth=8, heads=6):
        super().__init__()
        self.proj = nn.Linear(16, d); self.pos = nn.Parameter(torch.randn(1, GH*GW, d)*.02)
        self.tmlp = nn.Sequential(nn.Linear(d, 4*d), nn.SiLU(), nn.Linear(4*d, d)); self.d = d
        self.lay = SmallLayoutEnc(d); self.blocks = nn.ModuleList([SmallBlock(d, heads) for _ in range(depth)])
        self.nf = nn.LayerNorm(d, elementwise_affine=False)
        self.ada_f = nn.Sequential(nn.SiLU(), nn.Linear(d, 2*d)); self.head = nn.Linear(d, 16)
        for m in (self.ada_f[-1], self.head): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
    def forward(self, z, t, b, c):
        B = len(z)
        x = z.view(B, 4, GH, 2, GW, 2).permute(0, 2, 4, 1, 3, 5).reshape(B, GH*GW, 16)
        x = self.proj(x)+self.pos; e = self.tmlp(t_embed(t, self.d)); ctx = self.lay(b, c)
        for bl in self.blocks: x = bl(x, e, ctx)
        s, h = self.ada_f(e)[:, None].chunk(2, -1); x = self.head(self.nf(x)*(1+s)+h)
        return x.view(B, GH, GW, 4, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(B, 4, LH, LW)

ARMS_A = ["uniform", "importance", "entropy", "random"]
BS_A, LR_A, W_A = 32, 2e-4, 5.0

def loss_weight(ids, fl, arm):
    if arm == "uniform": return torch.ones(len(ids), 1, LH, LW, device=dev)
    W = 1 + (W_A-1)*flip_map(WMAP[arm][ids], fl).float()
    return (W / W.mean((1, 2), keepdim=True))[:, None]

@torch.no_grad()
def eval_A(model, ids, bs=100):
    "Per-image weighted error sums, so errors can be pooled or resampled later."
    model.eval(); R = {k: [] for k in ("sv", "wv", "sb", "wb")}
    for s in range(0, len(ids), bs):
        i = ids[s:s+bs]; g = torch.Generator(device=dev).manual_seed(1234+s)
        z0 = latent(i, torch.zeros(len(i), dtype=torch.long, device=dev), g)
        wv, wb = VRU[i], (1-torch.maximum(VRU[i], VEH[i])).clamp(0, 1); se = 0
        for t_ in EVAL_T:
            eps = torch.randn(z0.shape, generator=g, device=dev); t = torch.full((len(i),), t_, device=dev)
            with amp(): p = model(q_sample(z0, t, eps), t, BOX[i], CLS[i])
            se = se + (p.float()-eps).pow(2).mean(1)/len(EVAL_T)
        for k, v in (("sv", se*wv), ("wv", wv), ("sb", se*wb), ("wb", wb)): R[k] += v.sum((1, 2)).tolist()
    model.train(); return R
pooled = lambda R, r: sum(R["s"+r])/sum(R["w"+r])

def train_A(arm, seed):
    done, ck = f"{OUT}/logs/A_{arm}_sd{seed}.json", f"{OUT}/ckpt/A_{arm}_sd{seed}.pt"
    if os.path.exists(done): return json.load(open(done))
    torch.manual_seed(seed); model = SmallDiT().to(dev)
    ema = {k: v.detach().clone() for k, v in model.named_parameters()}
    opt = torch.optim.AdamW(model.parameters(), lr=LR_A, weight_decay=0.0)
    scaler = torch.amp.GradScaler(dev, enabled=not BF16); step, hist = 0, []
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"]); ema = s["ema"]; opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        step, hist = s["step"], s["hist"]; print(f"  resumed at step {step}")
    tr = IDX["train"]; per = len(tr)//BS_A; ep = -1; gen = torch.Generator(device=dev); t0, s0 = time.time(), step
    while step < STEPS:
        # Order and noise depend only on (seed, step): all arms see the same data,
        # and a resumed run is the same as an uninterrupted one.
        if step//per != ep:
            ep = step//per; order = tr[torch.randperm(len(tr), generator=gen.manual_seed(10**6*(seed+1)+ep), device=dev)]
        ids = order[(step%per)*BS_A:(step%per+1)*BS_A]; gen.manual_seed(10**9*(seed+1)+step)
        fl  = (torch.rand(BS_A, generator=gen, device=dev) < .5).long()
        z0  = latent(ids, fl, gen); t = torch.randint(0, T_STEPS, (BS_A,), generator=gen, device=dev)
        eps = torch.randn(z0.shape, generator=gen, device=dev)
        with amp(): p = model(q_sample(z0, t, eps), t, flip_boxes(BOX[ids], MSK[ids], fl), CLS[ids])   # FIX: boxes flipped
        loss = ((p.float()-eps).pow(2)*loss_weight(ids, fl, arm)).mean()                              # FIX: weights flipped
        scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            d = min(.9999, (1+step)/(10+step))
            for k, v in model.named_parameters(): ema[k].lerp_(v, 1-d)
        step += 1
        if step % max(STEPS//6, 1) == 0 or step == STEPS:
            R = eval_A(model, IDX["val"][:128]); hist.append(dict(step=step, vru=pooled(R, "v"), bg=pooled(R, "b")))
            save_atomic(dict(model=model.state_dict(), ema=ema, opt=opt.state_dict(), scaler=scaler.state_dict(), step=step, hist=hist), ck)
            left = (time.time()-t0)/(step-s0)*(STEPS-step)/60
            print(f"    step {step:5d}  VRU {hist[-1]['vru']:.4f}  bg {hist[-1]['bg']:.4f}  about {left:.0f} min left for this run", flush=True)
    out = dict(arm=arm, seed=seed, hist=hist, raw=eval_A(model, IDX["val"]))
    model.load_state_dict({**model.state_dict(), **ema}); out["ema"] = eval_A(model, IDX["val"])
    dump_json(out, done); del model, opt, ema; gc.collect()
    if dev == "cuda": torch.cuda.empty_cache()
    return out

RA, tA = {}, time.time()
for sd in SEEDS:
    for arm in ARMS_A:
        print(f"seed {sd} | {arm}"); RA[arm, sd] = train_A(arm, sd)
print(f"Part A training finished ({(time.time()-tA)/60:.0f} min in this session)")

# ---- 5. Part A results -------------------------------------------------
def t_ci(d):
    d = np.asarray(d, float); h = stats.t.ppf(.975, len(d)-1)*d.std(ddof=1)/math.sqrt(len(d))
    return d.mean(), d.mean()-h, d.mean()+h
def boot_A(a, b, r, w, n=4000):
    "Resample images; the trained models stay fixed."
    X = {q: np.array([[RA[q, s][w]["s"+r] for s in SEEDS], [RA[q, s][w]["w"+r] for s in SEEDS]]) for q in (a, b)}
    rng = np.random.default_rng(0); m = X[a].shape[-1]; out = []
    for _ in range(n):
        i = rng.integers(0, m, m); e = {q: (X[q][0][:, i].sum(1)/X[q][1][:, i].sum(1)).mean() for q in X}
        out.append(e[a]-e[b])
    return np.percentile(out, [2.5, 97.5])

SUM = dict(smoke=SMOKE, partA={}, partB={})
for w, title in (("ema", "AVERAGED WEIGHTS (main)"), ("raw", "RAW WEIGHTS (as in the original study)")):
    print(f"\n{title}\n{'arm':12s}{'VRU error':>20s}{'background error':>20s}")
    E = {(a, r): np.array([pooled(RA[a, s][w], r) for s in SEEDS]) for a in ARMS_A for r in "vb"}
    for a in ARMS_A: print(f"{a:12s}" + "".join(f"{E[a, r].mean():>12.4f} ± {E[a, r].std():.4f}" for r in "vb"))
    print(f"\n{'contrast':26s}{'region':>8s}{'mean':>10s}   {'seeds':28s}{'95% CI, seeds':>22s}{'95% CI, images':>22s}")
    for a, b in (("importance", "uniform"), ("importance", "entropy"), ("entropy", "uniform"), ("random", "uniform"), ("importance", "random")):
        for r in "vb":
            d = E[a, r]-E[b, r]; m, lo, hi = t_ci(d); bl, bh = boot_A(a, b, r, w)
            print(f"{a+' - '+b:26s}{'VRU' if r=='v' else 'bg':>8s}{m:>+10.4f}   {' '.join(f'{x:+.4f}' for x in d):28s}{f'[{lo:+.4f}, {hi:+.4f}]':>22s}{f'[{bl:+.4f}, {bh:+.4f}]':>22s}")
            SUM["partA"][f"{w}|{a}-{b}|{r}"] = dict(mean=m, seeds=d.tolist(), t_ci=[lo, hi], boot_ci=[bl, bh])
    SUM["partA"][w] = {f"{a}|{r}": E[a, r].tolist() for a in ARMS_A for r in "vb"}
r_ = SUM["partA"]["ema|importance-uniform|v"]; lo, hi = r_["t_ci"]
print("\nMain comparison (importance - uniform, VRU):",
      "importance lowers VRU error" if hi < 0 else "importance raises VRU error" if lo > 0 else
      "not resolved with 3 seeds; this is not evidence that the two are equal")
dump_json(SUM, f"{OUT}/logs/summary.json")

# ---- 6. Rebuild the Phase 2 model and confirm it matches your logs -----
K, NC, NL, P = 128, GH*GW, LH*LW, 2
_i, _j = np.divmod(np.arange(NC), GW); _p, _q = np.divmod(np.arange(4), 2)
CELL2LAT = torch.from_numpy((_i[:, None]*2+_p[None])*LW + (_j[:, None]*2+_q[None])).long().to(dev)
def sincos2d(dim, xy):
    q = dim//4; om = 1/(10000**(torch.arange(q, dtype=torch.float64)/q))
    return torch.cat([f(xy[:, k:k+1].double()*om[None]) for k in range(2) for f in (torch.sin, torch.cos)], 1).float()
_r, _c = np.divmod(np.arange(NL), LW)
COORD_C = torch.stack([torch.from_numpy(_i).float()*2+1, torch.from_numpy(_j).float()*2+1], 1)
COORD_F = torch.stack([torch.from_numpy(_r).float()+.5, torch.from_numpy(_c).float()+.5], 1)

class DynamicPatchify(nn.Module):
    def __init__(self, d, k):
        super().__init__(); self.k = k
        self.emb_c, self.emb_f = nn.Linear(16, d), nn.Linear(4, d); self.out_c, self.out_f = nn.Linear(d, 16), nn.Linear(d, 4)
        self.grain_emb = nn.Parameter(torch.randn(2, d)*.02)
        self.register_buffer("pos_c", sincos2d(d, COORD_C)); self.register_buffer("pos_f", sincos2d(d, COORD_F))
    def tokens(self, z, grain):
        o = torch.argsort(grain.flatten(1).int(), dim=1, stable=True); n = NC-self.k; B = len(z)
        cc, cp, fp = o[:, :n], CELL2LAT[o[:, :n]].flatten(1), CELL2LAT[o[:, n:]].flatten(1)
        flat = z.flatten(2).transpose(1, 2); take = lambda p: flat.gather(1, p[..., None].expand(-1, -1, 4)); h = []
        if n:      h.append(self.emb_c(take(cp).reshape(B, n, 16)) + self.pos_c[cc] + self.grain_emb[0])
        if self.k: h.append(self.emb_f(take(fp)) + self.pos_f[fp] + self.grain_emb[1])
        return torch.cat(h, 1), (cp, fp)
    def unpatchify(self, h, pos):
        n = NC-self.k; B = len(h); parts, where = [], []
        if n:      parts.append(self.out_c(h[:, :n]).reshape(B, -1, 4)); where.append(pos[0])
        if self.k: parts.append(self.out_f(h[:, n:]));                   where.append(pos[1])
        v, w = torch.cat(parts, 1), torch.cat(where, 1)
        return torch.zeros(B, NL, 4, device=h.device, dtype=v.dtype).scatter(1, w[..., None].expand(-1, -1, 4), v).transpose(1, 2).reshape(B, 4, LH, LW)

mod = lambda x, sh, sc: x*(1+sc[:, None])+sh[:, None]
class LayoutEncoder(nn.Module):
    def __init__(self, d, n_cls=len(CLASS_NAMES), nf=8):
        super().__init__(); self.register_buffer("freq", 2.**torch.arange(nf)*math.pi); self.cls = nn.Embedding(n_cls, d)
        self.mlp = nn.Sequential(nn.Linear(d+8*nf+1, d), nn.SiLU(), nn.Linear(d, d)); self.null = nn.Parameter(torch.randn(d)*.02)
    def forward(self, b, c, i, m, drop=None):
        p = b[..., None]*self.freq; ff = torch.cat([p.sin(), p.cos()], -1).flatten(2)
        h = self.mlp(torch.cat([self.cls(c), ff, i[..., None]], -1))*m[..., None]
        keep = m if drop is None else m*(~drop).float()[:, None]
        return torch.cat([self.null.expand(len(b), 1, -1), h], 1), torch.cat([torch.ones(len(b), 1, device=b.device), keep], 1)
class SelfAttn(nn.Module):
    def __init__(self, d, h): super().__init__(); self.h = h; self.qkv, self.proj = nn.Linear(d, 3*d), nn.Linear(d, d)
    def forward(self, x):
        B, n, D = x.shape; q, k, v = self.qkv(x).reshape(B, n, 3, self.h, D//self.h).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, n, D))
class CrossAttn(nn.Module):
    def __init__(self, d, h): super().__init__(); self.h = h; self.q, self.kv, self.proj = nn.Linear(d, d), nn.Linear(d, 2*d), nn.Linear(d, d)
    def forward(self, x, ctx, m):
        B, n, D = x.shape; q = self.q(x).reshape(B, n, self.h, D//self.h).transpose(1, 2)
        k, v = self.kv(ctx).reshape(B, ctx.shape[1], 2, self.h, D//self.h).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v, attn_mask=m[:, None, None].bool()).transpose(1, 2).reshape(B, n, D))
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__(); nrm = lambda: nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.n1, self.attn, self.nca, self.cross = nrm(), SelfAttn(d, h), nrm(), CrossAttn(d, h); self.ca_gate = nn.Parameter(torch.zeros(d))
        self.n2 = nrm(); self.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(approximate="tanh"), nn.Linear(4*d, d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6*d))
    def forward(self, x, c, ctx, m):
        s1, c1, g1, s2, c2, g2 = self.ada(c).chunk(6, -1)
        x = x + g1[:, None]*self.attn(mod(self.n1(x), s1, c1)); x = x + self.ca_gate*self.cross(self.nca(x), ctx, m)
        return x + g2[:, None]*self.mlp(mod(self.n2(x), s2, c2))
class PAD2iT(nn.Module):
    def __init__(self, k, d=384, depth=6, heads=6):
        super().__init__(); self.d = d; self.patch = DynamicPatchify(d, k)
        self.t_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d)); self.layout = LayoutEncoder(d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.nf = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6); self.adaf = nn.Sequential(nn.SiLU(), nn.Linear(d, 2*d))
    def forward(self, z, t, grain, b, c, i, m, drop=None):
        h, pos = self.patch.tokens(z, grain); e = self.t_mlp(t_embed(t, self.d)); ctx, cm = self.layout(b, c, i, m, drop)
        for bl in self.blocks: h = bl(h, e, ctx, cm)
        s, sc = self.adaf(e).chunk(2, -1); return self.patch.unpatchify(mod(self.nf(h), s, sc), pos)

_g, _s = np.load(FILES["grains"]), np.load(FILES["synth"])
GRAIN = {k: torch.from_numpy(v.astype(bool)).to(dev) for k, v in
         dict(importance=lay["grain"], entropy=_g["ent"], random=_g["rnd"], block=_s["blk"], scatter=_s["sct"]).items()}
# name -> (label, fine cells, allocation signal)
ARMS_B = dict(dit_s_layout=("uniform coarse", 0, "importance"), pa_d2it_s=("importance", K, "importance"), d2it_s=("entropy", K, "entropy"),
              random_s=("random", K, "random"), block_s=("block", K, "block"), scatter_s=("scatter", K, "scatter"), oracle_s=("uniform fine", NC, "importance"))
MB = int(min(np.percentile(np.diff(off), 99.5)+8, np.diff(off).max(), 96))     # same box limit as Phase 2 training
def cond(ids, sig): return GRAIN[sig][ids], BOX[ids, :MB], CLS[ids, :MB], IMP[ids, :MB], MSK[ids, :MB]
def load_B(name, sd):
    s = torch.load(f"{ROOT}/v2/checkpoints/p2_{name}_sd{sd}_s006000_ema.pt", map_location=dev, weights_only=False); assert s["step"] == 6000
    net = PAD2iT(ARMS_B[name][1]).to(dev).eval().requires_grad_(False); net.load_state_dict({k: v.float() for k, v in s["ema"].items()}); return net

@torch.no_grad()
def probe(net, sig):
    "The 128-image check from Phase 2, with the same seed and noise."
    ids = IDX["val"][:128]; g = torch.Generator(device=dev).manual_seed(1234)
    z0 = latent(ids, torch.zeros(len(ids), dtype=torch.long, device=dev), g); eps = torch.randn((4,)+z0.shape, device=dev, generator=g)
    wv, wb = VRU[ids], (1-torch.maximum(VRU[ids], VEH[ids])).clamp(0, 1); v = b = 0
    for li, t_ in enumerate(EVAL_T):
        t = torch.full((len(ids),), t_, device=dev)
        with amp(): p = net(q_sample(z0, t, eps[li]), t, *cond(ids, sig))
        se = (p.float()-eps[li]).pow(2).mean(1); v += ((se*wv).sum()/wv.sum()).item()/4; b += ((se*wb).sum()/wb.sum()).item()/4
    return v, b

assert not no_ck, "Part B needs these checkpoints:\n  " + "\n  ".join(no_ck)
print(f"{'model':22s}{'VRU here':>10s}{'logged':>10s}{'bg here':>10s}{'logged':>10s}"); worst = 0
for name, (lab, k, sig) in ARMS_B.items():
    for sd in SEEDS:
        h = json.load(open(f"{ROOT}/v2/logs/p2_{name}_sd{sd}_done.json"))[-1]; net = load_B(name, sd); v, b = probe(net, sig); del net
        worst = max(worst, abs(v-h["vru"]), abs(b-h["bg"])); print(f"{lab+f' sd{sd}':22s}{v:>10.4f}{h['vru']:>10.4f}{b:>10.4f}{h['bg']:>10.4f}")
assert worst < 2e-3, f"Rebuilt models do not reproduce the Phase 2 logs (largest gap {worst:.4f}). Stop here and do not use Part B."
print(f"All 21 models reproduce their logged errors (largest gap {worst:.5f})")

# ---- 7. Sampler, detector and AP ---------------------------------------
from diffusers import AutoencoderKL
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights as DW
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(dev).eval().requires_grad_(False)
detector = fasterrcnn_resnet50_fpn_v2(weights=DW.COCO_V1).to(dev).eval().requires_grad_(False)
COCO = DW.COCO_V1.meta["categories"]
# group -> (Cityscapes class ids in the layout, COCO class id). COCO calls riders "person" too.
GROUPS = dict(person=((1, 2), COCO.index("person")), car=((3,), COCO.index("car")))

@torch.no_grad()
def decode(z): return torch.cat([(vae.decode(q.float()/VAE_SCALE).sample.clamp(-1, 1)+1)/2 for q in z.split(16)])

@torch.no_grad()
def ddim(net, ids, sig, seed, t_start=None, guidance=2.0):
    B = len(ids); g = torch.Generator(device=dev).manual_seed(seed); c = cond(ids, sig)
    seq = torch.linspace(0, T_STEPS-1, DDIM).long().flip(0).tolist()
    if t_start is None: z = torch.randn((B, 4, LH, LW), device=dev, generator=g)
    else:
        seq = [t_start] + [t for t in seq if t < t_start]
        z0 = LM[ids, 0].float()*VAE_SCALE; z = q_sample(z0, torch.full((B,), t_start, device=dev), torch.randn(z0.shape, device=dev, generator=g))
    drop = torch.arange(2*B, device=dev) >= B
    for n, t_ in enumerate(seq):
        with amp(): o = net(torch.cat([z, z]), torch.full((2*B,), t_, device=dev), *[torch.cat([x, x]) for x in c], drop=drop).float()
        e = o[B:] + guidance*(o[:B]-o[B:]); a = ABAR[t_]; ap = ABAR[seq[n+1]] if n+1 < len(seq) else torch.ones((), device=dev)
        z = ap.sqrt()*((z-(1-a).sqrt()*e)/a.sqrt()).clamp(-4, 4) + (1-ap).sqrt()*e
    return z

@torch.no_grad()
def detect(x):
    "x in [0, 1]. Returns rows of (image, COCO class, score, x0, y0, x1, y1)."
    R = []
    for s in range(0, len(x), 8):
        for j, o in enumerate(detector(list(x[s:s+8]))):
            n = len(o["scores"]); R.append(torch.cat([torch.full((n, 1), s+j, device=dev), o["labels"][:, None], o["scores"][:, None], o["boxes"]], 1).float().cpu())
    return torch.cat(R).numpy()

VAL = IDX["val"][:N_GEN]; VAL_NP = VAL.cpu().numpy(); MIN_H = 16
def gt_of(group):
    "Per image: boxes in pixels, and whether to ignore them (under 16 px tall)."
    ids, _ = GROUPS[group]; out = []
    for k in VAL_NP:
        b = box[k][np.isin(cls[k], ids)]*np.array([IMG_W, IMG_H, IMG_W, IMG_H]); out.append((b, (b[:, 3]-b[:, 1]) < MIN_H))
    return out
GT = {g: gt_of(g) for g in GROUPS}
_r = np.random.default_rng(0); SHUF = _r.permutation(len(VAL_NP))
while (SHUF == np.arange(len(SHUF))).any(): SHUF = _r.permutation(len(VAL_NP))      # no image keeps its own layout

def match(det, group, shuffled=False, thr=.5):
    "COCO-style greedy matching. Returns (image, score, is_true_positive) sorted by score, and the number of boxes per image."
    gt = [GT[group][i] for i in SHUF] if shuffled else GT[group]; det = det[det[:, 1] == GROUPS[group][1]]; out = []
    for i, (b, ig) in enumerate(gt):
        d = det[det[:, 0] == i]; d = d[np.argsort(-d[:, 2], kind="stable")]; used = np.zeros(len(b), bool)
        for q in d:
            tp = 0
            if len(b):
                wh = (np.minimum(b[:, 2:], q[5:7])-np.maximum(b[:, :2], q[3:5])).clip(0); inter = wh.prod(1)
                ad, ab = (q[5]-q[3])*(q[6]-q[4]), (b[:, 2:]-b[:, :2]).prod(1); iou = inter/np.where(ig, ad, ad+ab-inter).clip(1e-9)
                ok = np.where(~ig & ~used & (iou >= thr))[0]
                if len(ok): used[ok[iou[ok].argmax()]] = True; tp = 1
                elif (ig & (iou >= thr)).any(): continue                 # falls on an ignored small object
            out.append((i, q[2], tp))
    M = np.array(out, float).reshape(-1, 3); return M[np.argsort(-M[:, 1], kind="stable")], np.array([(~ig).sum() for _, ig in gt])
def ap(M, ngt, w=None):
    "101-point average precision. w = how often each image is drawn (for the bootstrap)."
    w = np.ones(len(ngt)) if w is None else w; tot = (w*ngt).sum()
    if tot == 0 or len(M) == 0: return 0.0
    q = w[M[:, 0].astype(int)]; tp, fp = np.cumsum(q*M[:, 2]), np.cumsum(q*(1-M[:, 2])); rec, pre = tp/tot, tp/np.maximum(tp+fp, 1e-9)
    pre = np.maximum.accumulate(pre[::-1])[::-1]; i = np.searchsorted(rec, np.linspace(0, 1, 101)-1e-9); return float(np.where(i < len(pre), pre[np.minimum(i, len(pre)-1)], 0).mean())

real = torch.from_numpy(np.stack([np.asarray(IMGS[k]) for k in VAL_NP])).permute(0, 3, 1, 2)
def cached(path, fn):
    if not os.path.exists(path): np.savez_compressed(path + ".tmp.npz", det=fn()); os.replace(path + ".tmp.npz", path)
    return np.load(path)["det"]
def in_batches(f, bs=32):
    R = []
    for s in range(0, len(VAL), bs):
        d = detect(f(s, min(s+bs, len(VAL)))); d[:, 0] += s; R.append(d)
    return np.concatenate(R)
REF = {"real crops": cached(f"{OUT}/det/real.npz", lambda: in_batches(lambda a, b: real[a:b].to(dev).float()/255)),
       "autoencoder": cached(f"{OUT}/det/vae.npz", lambda: in_batches(lambda a, b: decode(LM[VAL[a:b], 0].float()*VAE_SCALE)))}
for n, d in REF.items(): print(f"{n:14s}" + "  ".join(f"{g} AP50 {ap(*match(d, g)):.3f} (shuffled {ap(*match(d, g, True)):.3f})" for g in GROUPS))

# ---- 8. Generate and detect: 7 arms x 3 seeds x 2 modes ----------------
MODES = dict(noise=None, t400=400); DET, todo = {}, [(m, a, s) for m in MODES for s in SEEDS for a in ARMS_B]
path = lambda m, a, s: f"{OUT}/det/{m}_{a}_sd{s}.npz"
left = [x for x in todo if not os.path.exists(path(*x))]; print(f"{len(todo)-len(left)} of {len(todo)} already done"); t0, n = time.time(), 0
for m, a, s in todo:
    if (m, a, s) in left:
        net = load_B(a, s); sig = ARMS_B[a][2]; keep = []
        def gen(i, j):
            # The starting noise depends on the images and the seed, not on the arm.
            x = decode(ddim(net, VAL[i:j], sig, 1000*s+i, MODES[m]))
            if i == 0: keep.append((x[:8]*255).byte().cpu().numpy())
            return x
        DET[m, a, s] = cached(path(m, a, s), lambda: in_batches(gen)); np.save(f"{OUT}/det/samples_{m}_{a}_sd{s}.npy", keep[0]); del net; n += 1
        print(f"  {m:6s}{ARMS_B[a][0]:16s}seed {s} | about {(time.time()-t0)/n*(len(left)-n)/60:.0f} min left", flush=True)
    else: DET[m, a, s] = cached(path(m, a, s), None)

# ---- 9. Part B results -------------------------------------------------
MT = {(m, a, s, g): match(DET[m, a, s], g) for (m, a, s) in DET for g in GROUPS}
def boot_B(m, a, b, g, n=2000):
    rng = np.random.default_rng(0); N_ = len(VAL); out = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, N_, N_), minlength=N_).astype(float); out.append(np.mean([ap(*MT[m, a, s, g], w)-ap(*MT[m, b, s, g], w) for s in SEEDS]))
    return np.percentile(out, [2.5, 97.5])
nb = 100 if SMOKE else 2000
for m, title in (("noise", "FROM NOISE (main)"), ("t400", "FROM t = 400 (preservation)")):
    A = {(a, g): np.array([ap(*MT[m, a, s, g]) for s in SEEDS]) for a in ARMS_B for g in GROUPS}
    Z = {(a, g): np.array([ap(*match(DET[m, a, s], g, True)) for s in SEEDS]) for a in ARMS_B for g in GROUPS}
    print(f"\n{title}\n{'arm':16s}" + "".join(f"{g+' AP50':>20s}{'shuffled':>10s}" for g in GROUPS))
    for a in ARMS_B: print(f"{ARMS_B[a][0]:16s}" + "".join(f"{A[a, g].mean():>12.3f} ± {A[a, g].std():.3f}{Z[a, g].mean():>10.3f}" for g in GROUPS))
    for n, d in REF.items(): print(f"{n:16s}" + "".join(f"{ap(*match(d, g)):>20.3f}{ap(*match(d, g, True)):>10.3f}" for g in GROUPS))
    gap = np.mean([A[a, "person"].mean()-Z[a, "person"].mean() for a in ARMS_B]); ok = bool(gap >= .02)
    print(f"Person AP above shuffled, mean over arms: {gap:+.3f} -> " + ("the test can be read" if ok else "TOO WEAK: do not rank the arms on this measure"))
    print(f"\n{'contrast':30s}{'mean':>9s}   {'seeds':24s}{'95% CI, seeds':>20s}{'95% CI, images':>20s}")
    for a, b in (("pa_d2it_s", "d2it_s"), ("pa_d2it_s", "dit_s_layout"), ("d2it_s", "dit_s_layout"), ("pa_d2it_s", "random_s"), ("oracle_s", "dit_s_layout"), ("block_s", "scatter_s")):
        d = A[a, "person"]-A[b, "person"]; mu, lo, hi = t_ci(d); bl, bh = boot_B(m, a, b, "person", nb); nm = f"{ARMS_B[a][0]} - {ARMS_B[b][0]}"
        print(f"{nm:30s}{mu:>+9.3f}   {' '.join(f'{x:+.3f}' for x in d):24s}{f'[{lo:+.3f}, {hi:+.3f}]':>20s}{f'[{bl:+.3f}, {bh:+.3f}]':>20s}")
        SUM["partB"][f"{m}|{nm}"] = dict(mean=mu, seeds=d.tolist(), t_ci=[lo, hi], boot_ci=[bl, bh])
    SUM["partB"][m] = dict(readable=ok, ap={f"{ARMS_B[a][0]}|{g}": A[a, g].tolist() for a in ARMS_B for g in GROUPS}, shuffled={f"{ARMS_B[a][0]}|{g}": Z[a, g].tolist() for a in ARMS_B for g in GROUPS})
SUM["partB"]["reference"] = {f"{n}|{g}": [ap(*match(d, g)), ap(*match(d, g, True))] for n, d in REF.items() for g in GROUPS}
dump_json(SUM, f"{OUT}/logs/summary.json")

# ---- 10. Sample figure, LaTeX rows and one zip to share ----------------
show = ["dit_s_layout", "pa_d2it_s", "d2it_s", "oracle_s"]
for m in MODES:
    fig, ax = plt.subplots(len(show)+1, 4, figsize=(12, 1.55*(len(show)+1)))
    for r, a in enumerate(["real"]+show):
        X = real[:4].numpy() if a == "real" else np.load(f"{OUT}/det/samples_{m}_{a}_sd0.npy")[:4]
        for c in range(4):
            ax[r, c].imshow(X[c].transpose(1, 2, 0)); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            for (x0, y0, x1, y1) in GT["person"][c][0]: ax[r, c].add_patch(plt.Rectangle((x0, y0), x1-x0, y1-y0, fill=False, ec="orange", lw=1))
        ax[r, 0].set_ylabel(a if a == "real" else ARMS_B[a][0], fontsize=9)
    plt.suptitle(f"First four validation layouts, seed 0, {'from noise' if m == 'noise' else 'from t = 400'} (boxes: people in the layout)", fontsize=10)
    plt.tight_layout(); plt.savefig(f"{OUT}/figs/samples_{m}.png", dpi=150); plt.show()

rows = ["% Part A: arm & VRU error & background error"]
for a in ARMS_A:
    v, b = (np.array(SUM["partA"]["ema"][f"{a}|{r}"]) for r in "vb"); rows.append(f"{a.capitalize()} & {v.mean():.4f} $\\pm$ {v.std():.4f} & {b.mean():.4f} $\\pm$ {b.std():.4f} \\\\")
rows.append("% Part B: arm & person AP50 (noise) & shuffled & person AP50 (t=400) & shuffled")
for lab, _, _ in ARMS_B.values():
    c = [np.mean(SUM["partB"][m][q][f"{lab}|person"]) for m in MODES for q in ("ap", "shuffled")]; rows.append(f"{lab.capitalize()} & " + " & ".join(f"{x:.3f}" for x in c) + " \\\\")
with open(f"{OUT}/logs/latex_rows.txt", "w") as f: f.write("\n".join(rows))
print("\n".join(rows))
Z_ = f"{OUT}/results_to_share.zip"
with zipfile.ZipFile(Z_, "w", zipfile.ZIP_DEFLATED) as z:
    for d in ("logs", "figs"):
        for f in sorted(os.listdir(f"{OUT}/{d}")):
            if f != "weight_maps.npz": z.write(f"{OUT}/{d}/{f}", f"{d}/{f}")
print(f"\nSaved {Z_} ({os.path.getsize(Z_)/1e6:.1f} MB)" + ("\nSMOKE TEST ONLY: set SMOKE = False and run again for real results." if SMOKE else ""))
