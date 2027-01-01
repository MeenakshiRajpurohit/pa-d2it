"""Importance allocation against published allocation rules, on public benchmarks.

EXP=1  Published model. Fine-tunes the official GeoDiffusion nuImages checkpoint (ICLR 2024) with
       five loss allocations that differ in nothing else, then scores generated images with a detector.
EXP=2  Token allocation. Trains the PA-D2iT small model from scratch on nuImages, COCO or Cityscapes
       crops with six token allocations (SOTA_DATA=nuimages, coco or cityscapes).

NUIM_ROOT=/path/nuimages EXP=1 python sota_compare.py            (add SOTA_SMOKE=1 for a quick test)
Every stage is saved. If the job stops, run the same command again."""
import os, sys, json, time, math, gc, zipfile, collections, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import stats
from scipy.ndimage import gaussian_filter

# ---- 1. Settings, fixed before any result is seen ----------------------
ENV   = os.environ.get
SMOKE = ENV("SOTA_SMOKE") == "1"
EXP   = ENV("EXP", "1"); assert EXP in ("1", "2"), "EXP must be 1 or 2"
DATA  = ENV("SOTA_DATA", "nuimages"); assert DATA in ("nuimages", "coco", "cityscapes")
assert EXP == "2" or DATA == "nuimages", "Experiment 1 uses nuImages, the data that the GeoDiffusion checkpoint was trained on"
ROOT  = os.path.expanduser(ENV(dict(nuimages="NUIM_ROOT", coco="COCO_ROOT", cityscapes="CITY_ROOT")[DATA], ""))
assert os.path.isdir(ROOT), "Set " + dict(nuimages="NUIM_ROOT to the folder that contains samples/", coco="COCO_ROOT to the folder that contains train2017/, val2017/ and annotations/", cityscapes="CITY_ROOT to the folder that contains leftImg8bit/ and gtFine/")[DATA]
OUT   = os.path.expanduser(ENV("SOTA_OUT", "~/sota_out")) + f"/exp{EXP}_{DATA}" + ("_smoke" if SMOKE else "")
for d in ("cache", "ckpt", "logs", "det", "figs"): os.makedirs(f"{OUT}/{d}", exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cpu" and not SMOKE: raise RuntimeError("No GPU found.")
BF16  = dev == "cpu" or torch.cuda.is_bf16_supported(including_emulation=False)
DTYPE = torch.bfloat16 if BF16 else torch.float16
amp   = lambda: torch.autocast(dev, DTYPE)
SEEDS = (0, 1) if SMOKE else (0, 1, 2)
print(f"experiment {EXP} on {DATA} | {torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU'} | {DTYPE} | output {OUT}", flush=True)

def save_atomic(obj, path): torch.save(obj, path + ".tmp"); os.replace(path + ".tmp", path)
def dump_json(obj, path):
    with open(path + ".tmp", "w") as f: json.dump(obj, f)
    os.replace(path + ".tmp", path)
def cached_npz(path, fn):
    if not os.path.exists(path): np.savez(path + ".tmp.npz", **fn()); os.replace(path + ".tmp.npz", path)
    return dict(np.load(path))

# ---- 2. Annotations ---------------------------------------------------
# People and two-wheelers are the vulnerable road users. nuImages draws a cycle and its rider as one box.
VRU_N = {"pedestrian", "person", "bicycle", "motorcycle"}
VEH_N = {"car", "truck", "bus", "train", "trailer", "construction_vehicle", "caravan"}
if DATA == "cityscapes":                             # riders have their own box here, so cycles count as vehicles, as in the original study
    VRU_N = {"person", "rider"}; VEH_N |= {"bicycle", "motorcycle"}
def ann_file(split):
    if DATA == "coco": return f"{ROOT}/annotations/instances_{split}2017.json"
    p = f"{OUT}/../nuimages_{split}.json"
    if not os.path.exists(p):                        # the annotation files published by the GeoDiffusion authors
        print(f"downloading the {split} annotations")
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/KaiChen1998/nuimages-geodiffusion/resolve/main/{split}/nuimages_v1.0-{split}.json", p + ".tmp"); os.replace(p + ".tmp", p)
    return p
def load_city(split):
    "Boxes around the Cityscapes polygons. Group labels are kept only to be ignored by the detector test."
    import glob
    fs = sorted(glob.glob(f"{ROOT}/gtFine/{split}/*/*_gtFine_polygons.json")); keep = VRU_N | VEH_N; out = []
    if not fs: raise SystemExit(f"No annotation files under {ROOT}/gtFine/{split}")
    for f in fs:
        d = json.load(open(f)); W, H = d["imgWidth"], d["imgHeight"]; b, n = [], []
        for o in d["objects"]:
            l, p = o["label"], np.asarray(o["polygon"], np.float32)
            if (l[:-5] if l.endswith("group") else l) not in keep or len(p) < 3: continue
            q = np.concatenate([p.min(0), p.max(0)]).clip(0, [W, H, W, H])
            if q[2]-q[0] >= 2 and q[3]-q[1] >= 2: b.append(q); n.append(l)
        out.append(dict(path=f"{ROOT}/leftImg8bit" + f[len(ROOT)+7:].replace("_gtFine_polygons.json", "_leftImg8bit.png"), cam="", W=W, H=H, box=np.array(b, np.float32).reshape(-1, 4), name=n))
    return out, sorted(keep)
def load_split(split):
    if DATA == "cityscapes": return load_city(split)
    d = json.load(open(ann_file(split))); names = {c["id"]: c["name"] for c in d["categories"]}; by = collections.defaultdict(list)
    for a in d["annotations"]:
        if not a.get("iscrowd"): by[a["image_id"]].append(a)
    out = []
    for i in d["images"]:
        W, H = i["width"], i["height"]; b, n = [], []
        for a in by[i["id"]]:
            x, y, w, h = a["bbox"]; q = [max(x, 0), max(y, 0), min(x+w, W), min(y+h, H)]
            if q[2]-q[0] >= 1 and q[3]-q[1] >= 1: b.append(q); n.append(names[a["category_id"]])
        rel = i["file_name"] if DATA == "nuimages" else f"{split}2017/{i['file_name']}"
        out.append(dict(path=f"{ROOT}/{rel}", cam=i.get("camera", ""), W=W, H=H, box=np.array(b, np.float32).reshape(-1, 4), name=n))
    return out, sorted(set(names.values()))
def tier(n): return 1.0 if n in VRU_N else 0.6 if n in VEH_N else 0.0        # the importance values of the original study
def pick(recs, n, ok, seed):
    c = [r for r in recs if ok(r)]; o = np.random.default_rng(seed).permutation(len(c))[:n]; return [c[i] for i in o]
def need_files(recs):
    miss = [r["path"] for r in recs if not os.path.exists(r["path"])]
    if miss:
        open(f"{OUT}/missing.txt", "w").write("\n".join(miss)); raise SystemExit(f"{len(miss)} of {len(recs)} images not found, for example {miss[0]}\nThe list is in {OUT}/missing.txt")
_LUT = np.exp(-.5*((np.arange(1021)[:, None]/1020-np.linspace(0, 1, 32)[None])/.01)**2).astype(np.float32)
def ent_map(gray, cell):
    "D2iT's texture signal: entropy of a Gaussian kernel density (32 bins, sigma 0.01), as in the DQ-VAE code that the paper builds on. gray in 0-255."
    H, W = gray.shape; h, w = H//cell, W//cell; q = np.rint(gray*4).astype(int).clip(0, 1020).reshape(h, cell, w, cell).transpose(0, 2, 1, 3).reshape(h*w, -1)
    p = _LUT[q].mean(1); p = p/(p.sum(1, keepdims=True)+1e-30)+1e-30; return -(p*np.log(p)).sum(1).reshape(h, w).astype(np.float32)

# ---- 3. Detector, AP by height, and KID --------------------------------
_det = _inc = None
@torch.no_grad()
def detect(x):
    "x in [0, 1]. Rows of (image, COCO class, score, x0, y0, x1, y1)."
    global _det
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights as DW
    if _det is None: _det = fasterrcnn_resnet50_fpn_v2(weights=DW.COCO_V1).to(dev).eval().requires_grad_(False)
    R = []
    for s in range(0, len(x), 8):
        for j, o in enumerate(_det(list(x[s:s+8]))):
            n = len(o["scores"]); R.append(torch.cat([torch.full((n, 1), s+j, device=dev), o["labels"][:, None], o["scores"][:, None], o["boxes"]], 1).float().cpu())
    return torch.cat(R).numpy()
@torch.no_grad()
def features(x):
    "ImageNet Inception features. The KID from these is only for comparing arms here, not with published FID or KID."
    global _inc
    from torchvision.models import inception_v3, Inception_V3_Weights as IW
    if _inc is None: _inc = inception_v3(weights=IW.IMAGENET1K_V1); _inc.fc = nn.Identity(); _inc = _inc.to(dev).eval().requires_grad_(False)
    x = F.interpolate(x, (299, 299), mode="bilinear", antialias=True, align_corners=False)
    return _inc((x-torch.tensor([.485, .456, .406], device=dev)[:, None, None])/torch.tensor([.229, .224, .225], device=dev)[:, None, None]).float().cpu().numpy()
def kid(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64); k = lambda u, v: (u@v.T/u.shape[1]+1)**3; n, m = len(a), len(b); aa, bb = k(a, a), k(b, b)
    return (aa.sum()-np.trace(aa))/(n*(n-1)) + (bb.sum()-np.trace(bb))/(m*(m-1)) - 2*k(a, b).mean()

PERSON, CAR, MIN_H = 1, 3, 16                                    # COCO class ids; people under 16 px are ignored
RANGES = {"person": (PERSON, 16, 1e9), "person 16-48 px": (PERSON, 16, 48), "person > 48 px": (PERSON, 48, 1e9), "car": (CAR, 16, 1e9)}
PEOPLE_IG = {"persongroup", "ridergroup"} if DATA == "cityscapes" else {"bicycle", "motorcycle"}
CAR_IG = {"truck", "bus", "trailer", "caravan", "construction_vehicle", "cargroup"}
def gt_boxes(boxes, names, group):
    "Boxes and flags: 0 find, 1 outside the size range, 2 other object to ignore (a detected rider belongs to a cycle box)."
    want = {"person", "pedestrian", "rider"} if RANGES[group][0] == PERSON else {"car"}; lo, hi = RANGES[group][1:]
    b = boxes.reshape(-1, 4); w = np.array([n in want for n in names], bool)
    ig = np.array([n in (PEOPLE_IG if RANGES[group][0] == PERSON else CAR_IG) for n in names], bool)
    g, x = b[w], b[ig]; h = g[:, 3]-g[:, 1]; return np.concatenate([g, x]), np.concatenate([((h < lo) | (h >= hi)).astype(int), np.full(len(x), 2)])
def match(det, gt, group, order=None, thr=.5):
    "COCO-style greedy matching. Returns (image, score, true positive) sorted by score, and boxes per image."
    c, lo, hi = RANGES[group]; det = det[det[:, 1] == c]; out = []; gt = gt if order is None else [gt[i] for i in order]
    for i, (b, ig) in enumerate(gt):
        d = det[det[:, 0] == i]; d = d[np.argsort(-d[:, 2], kind="stable")]; used = np.zeros(len(b), bool)
        for q in d:
            tp = 0
            if len(b):
                inter = (np.minimum(b[:, 2:], q[5:7])-np.maximum(b[:, :2], q[3:5])).clip(0).prod(1); ad, ab = (q[5]-q[3])*(q[6]-q[4]), (b[:, 2:]-b[:, :2]).prod(1)
                iou, ioa = inter/np.maximum(ad+ab-inter, 1e-9), inter/max(ad, 1e-9); ok = np.where((ig == 0) & ~used & (iou >= thr))[0]
                if len(ok): used[ok[iou[ok].argmax()]] = True; tp = 1
                elif (((ig > 0) & (iou >= thr)) | ((ig == 2) & (ioa >= .5))).any(): continue
            if not tp and not lo <= q[6]-q[4] < hi: continue      # an unmatched detection outside the size range
            out.append((i, q[2], tp))
    M = np.array(out, float).reshape(-1, 3); return M[np.argsort(-M[:, 1], kind="stable")], np.array([(ig == 0).sum() for _, ig in gt])
def ap(M, ngt, w=None):
    "101-point average precision. w = how often each image is drawn (for the bootstrap)."
    w = np.ones(len(ngt)) if w is None else w; tot = (w*ngt).sum()
    if tot == 0 or len(M) == 0: return 0.0
    q = w[M[:, 0].astype(int)]; tp, fp = np.cumsum(q*M[:, 2]), np.cumsum(q*(1-M[:, 2])); rec, pre = tp/tot, tp/np.maximum(tp+fp, 1e-9)
    pre = np.maximum.accumulate(pre[::-1])[::-1]; i = np.searchsorted(rec, np.linspace(0, 1, 101)-1e-9); return float(np.where(i < len(pre), pre[np.minimum(i, len(pre)-1)], 0).mean())
def t_ci(d):
    d = np.asarray(d, float); h = stats.t.ppf(.975, len(d)-1)*d.std(ddof=1)/math.sqrt(len(d)); return d.mean(), d.mean()-h, d.mean()+h
def derange(n):
    r = np.random.default_rng(0); p = r.permutation(n)
    while (p == np.arange(n)).any(): p = r.permutation(n)
    return p

def report(DET, GT, arms, contrasts, refs, primary, extra):
    "Tables, paired contrasts with intervals, and the pre-set decision. DET[arm, seed] are detections."
    n = len(next(iter(GT.values()))); shuf = derange(n); S = dict(smoke=SMOKE, ap={}, contrasts={}, refs={}, extra=extra)
    MT = {(a, s, g): match(DET[a, s], GT[g], g) for a in arms for s in SEEDS for g in GT}; A = {(a, g): np.array([ap(*MT[a, s, g]) for s in SEEDS]) for a in arms for g in GT}
    print("\nAP50 on generated images, mean ± sd over seeds\n" + f"{'arm':26s}" + "".join(f"{g:>20s}" for g in GT) + f"{'people, shuffled':>18s}" + "".join(f"{k:>18s}" for k in extra))
    sh = {}
    for a in arms:
        sh[a] = np.mean([ap(*match(DET[a, s], GT["person"], "person", shuf)) for s in SEEDS])
        print(f"{a:26s}" + "".join(f"{A[a, g].mean():>12.3f} ± {A[a, g].std(ddof=1):.3f}" for g in GT) + f"{sh[a]:>18.3f}" + "".join(f"{np.mean(extra[k][a]):>18.5f}" for k in extra))
        S["ap"][a] = {g: A[a, g].tolist() for g in GT} | {"shuffled": float(sh[a])}
    for r, d in refs.items():
        S["refs"][r] = {g: ap(*match(d, GT[g], g)) for g in GT}; print(f"{r:26s}" + "".join(f"{S['refs'][r][g]:>20.3f}" for g in GT))
    gap = np.mean([A[a, "person"].mean()-sh[a] for a in arms]); readable = bool(gap >= .02); S["readable"] = readable
    print(f"\nPeople AP above shuffled layouts: {gap:+.3f} -> " + ("the test can be read" if readable else "TOO WEAK: do not rank the arms on this measure"))
    print(f"\n{'contrast':46s}{'group':18s}{'mean':>8s}   {'seeds':26s}{'95% CI, seeds':>18s}{'95% CI, images':>18s}"); rng = np.random.default_rng(0)
    W = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(50 if SMOKE else 2000)]
    for a, b in contrasts:
        for g in GT:
            d = A[a, g]-A[b, g]; m, lo, hi = t_ci(d); bs = [np.mean([ap(*MT[a, s, g], w)-ap(*MT[b, s, g], w) for s in SEEDS]) for w in W]; bl, bh = np.percentile(bs, [2.5, 97.5])
            print(f"{a+' - '+b:46s}{g:18s}{m:>+8.3f}   {' '.join(f'{x:+.3f}' for x in d):26s}{f'[{lo:+.3f}, {hi:+.3f}]':>18s}{f'[{bl:+.3f}, {bh:+.3f}]':>18s}", flush=True)
            S["contrasts"][f"{a} - {b} | {g}"] = dict(mean=float(m), seeds=d.tolist(), t_ci=[lo, hi], boot_ci=[bl, bh])
    c = S["contrasts"][" - ".join(primary) + " | person"]; same = len({x > 0 for x in c["seeds"]}) == 1; bl, bh = c["boot_ci"]
    v = "cannot be read" if not readable else f"{primary[0]} is better" if bl > 0 and same else f"{primary[0]} is worse" if bh < 0 and same else "not resolved (this does not show that the two are equal)"
    S["decision"] = v; print(f"\nMAIN COMPARISON, fixed in advance: {primary[0]} - {primary[1]}, people AP50: {v}\n  rule: the image interval excludes zero and every seed has the same sign"); return S

def finish(S):
    dump_json(S, f"{OUT}/logs/summary.json"); z = f"{OUT}/results_to_share.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for d in ("logs", "figs"):
            for x in sorted(os.listdir(f"{OUT}/{d}")): f.write(f"{OUT}/{d}/{x}", f"{d}/{x}")
    print(f"\nSaved {z}" + ("\nSMOKE TEST ONLY: these numbers are meaningless." if SMOKE else ""))

# ======================= EXPERIMENT 1: published model ===================
def exp1():
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler, DDPMScheduler
    from diffusers.training_utils import cast_training_params
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    CKPT = ENV("GEO_CKPT", "KaiChen1998/geodiffusion-nuimages-512x512"); FS, VS = 64, .18215
    N_TR, N_VA, STEPS, SAVE, INFER = (int(x) for x in ENV("SOTA_SMOKE_SIZE", "16,8,4,2,4").split(",")) if SMOKE else (12000, 1000, 4000, 500, 30)
    BS, LR, RANK, CFG, OW, OH = int(ENV("SOTA_BS", "1" if SMOKE else "8")), 1e-4, 32, 5.0, 800, 450
    SBS = int(ENV("SOTA_SAMPLE_BS", "2" if SMOKE else "8"))
    # Loss weight per latent position. Every map is divided by its mean, so the arms spend the same total weight.
    ARMS = ["uniform", "GeoDiffusion", "entropy", "importance", "GeoDiffusion + importance"]
    has = lambda r: any(n in VRU_N for n in r["name"]) and len(r["name"]) <= 22                  # 22 boxes fit in the prompt
    tall = lambda r: has(r) and any(n == "pedestrian" and b[3]-b[1] >= 32 for n, b in zip(r["name"], r["box"]))   # 32 px of 900 = 16 of 450
    TR, VA = pick(load_split("train")[0], N_TR, has, 0), pick(load_split("val")[0], N_VA, tall, 1); need_files(TR+VA)
    print(f"{len(TR)} training and {len(VA)} validation images; pedestrians to find: {sum(sum(gt_boxes(r['box']*.5, r['name'], 'person')[1] == 0) for r in VA)}")

    pipe = StableDiffusionPipeline.from_pretrained(CKPT, torch_dtype=DTYPE, safety_checker=None, feature_extractor=None, requires_safety_checker=False).to(dev)
    pipe.set_progress_bar_config(disable=True); ns = DDPMScheduler.from_config(pipe.scheduler.config); pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    unet = pipe.unet; pipe.vae.requires_grad_(False); pipe.text_encoder.requires_grad_(False); unet.requires_grad_(False)
    assert len(pipe.tokenizer) == 311552, "location tokens are missing from the tokenizer"

    # -- the prompt, exactly as in the GeoDiffusion code
    T = {"construction_vehicle": "construction", "traffic_cone": "cone"}
    def loc(x, y): return f"<l{int(round(y*511))*512 + int(round(x*511))}>"
    def norm(r): return (r["box"]/np.array([r["W"], r["H"], r["W"], r["H"]], np.float32)).clip(0, 1)
    def prompt(r, order):
        b = norm(r); return f"A driving scene image of {' '.join(r['cam'].lower().split('_'))} camera with " + " ".join(f"{T.get(r['name'][i], r['name'][i])} {loc(*b[i][:2])} {loc(*b[i][2:])}" for i in order)
    def embed(ps):
        t = pipe.tokenizer(ps, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(dev)
        with torch.no_grad(): return pipe.text_encoder(t)[0]

    # -- weight maps
    def w_geo(r, order, boost=1.0):
        "The released training setting: weight 2, divided by box area^0.2, doubled for truck, bicycle and motorcycle; later boxes overwrite."
        m = np.zeros((FS, FS), np.float32); c = np.rint(norm(r)*FS).astype(int)
        for i in order:
            x0, y0, x1, y1 = c[i]; w = 2.0*((y1-y0+1)*(x1-x0+1))**-.2*(2 if r["name"][i] in ("truck", "bicycle", "motorcycle") else 1)
            m[y0:y1, x0:x1] = w*(boost if r["name"][i] in VRU_N else 1)
        m[m == 0] = (FS*FS)**-.2; return m
    def w_imp(r):
        "Ours: 1 + 4 x importance (road users at risk 1.0, vehicles 0.6), so 5, 3.4 and 1. Every box covers at least one position."
        m = np.ones((FS, FS), np.float32)
        for (x0, y0, x1, y1), n in zip(norm(r)*FS, r["name"]):
            if tier(n):
                i0, j0 = min(int(y0), FS-1), min(int(x0), FS-1); s = np.s_[i0:max(i0+1, math.ceil(y1)), j0:max(j0+1, math.ceil(x1))]; m[s] = np.maximum(m[s], 1+4*tier(n))
        return m
    def weight(arm, r, ent, order):
        if arm == "uniform": m = np.ones((FS, FS), np.float32)
        elif arm == "GeoDiffusion": m = w_geo(r, order)
        elif arm == "GeoDiffusion + importance": m = w_geo(r, order, 3.0)
        else:
            m = w_imp(r)
            if arm == "entropy":                                  # the same set of weights, placed by texture instead of by importance
                e = np.empty(FS*FS, np.float32); e[np.argsort(-ent.ravel(), kind="stable")] = np.sort(m.ravel())[::-1]; m = e.reshape(FS, FS)
        return m/m.mean()

    # -- latents of the training images; real validation images at 800 x 450 after the same 512 x 512 squeeze
    def read(r): return np.asarray(Image.open(r["path"]).convert("RGB").resize((512, 512), Image.BICUBIC))
    def enc():
        M, S, E = [], [], []; t0 = time.time()
        with ThreadPoolExecutor(8) as ex, torch.no_grad():
            for s in range(0, len(TR), 16):
                x = np.stack(list(ex.map(read, TR[s:s+16]))); E += [ent_map(q @ np.array([.299, .587, .114], np.float32), 8) for q in x.astype(np.float32)]
                q = pipe.vae.encode((torch.from_numpy(x).to(dev).permute(0, 3, 1, 2)/127.5-1).to(DTYPE)).latent_dist; M.append(q.mean.float().cpu().numpy().astype(np.float16)); S.append(q.std.float().cpu().numpy().astype(np.float16))
                if s//16 % 50 == 0: print(f"  encoded {s}/{len(TR)} ({time.time()-t0:.0f}s)", flush=True)
        return dict(mean=np.concatenate(M), std=np.concatenate(S), ent=np.stack(E).astype(np.float16))
    C = cached_npz(f"{OUT}/cache/train.npz", enc)
    out_size = lambda x: F.interpolate(x.float(), (OH, OW), mode="bilinear", antialias=True, align_corners=False).clamp(0, 1)
    def real():
        D, Q = [], []
        for s in range(0, len(VA), 8):
            x = out_size(torch.from_numpy(np.stack([read(r) for r in VA[s:s+8]])).to(dev).permute(0, 3, 1, 2)/255); d = detect(x); d[:, 0] += s; D.append(d); Q.append(features(x))
        return dict(det=np.concatenate(D), feat=np.concatenate(Q))
    REAL = cached_npz(f"{OUT}/det/real.npz", real)

    fig, ax = plt.subplots(2, 3, figsize=(12, 7)); k = max(range(min(200, len(TR))), key=lambda i: sum(n == "pedestrian" for n in TR[i]["name"])); o_ = range(len(TR[k]["name"]))
    for a, (t, m) in zip(ax.ravel(), [("training image", None)] + [(q, weight(q, TR[k], C["ent"][k].astype(np.float32), o_)) for q in ARMS]):
        a.set_title(t, fontsize=10); a.axis("off"); a.imshow(read(TR[k]) if m is None else m, cmap="magma", vmin=0, vmax=None if m is None else 10)
    plt.tight_layout(); plt.savefig(f"{OUT}/figs/weight_maps.png", dpi=150); plt.close()

    # -- one LoRA, reset for every run. Data, noise and prompts depend only on (seed, step), so the arms are paired.
    unet.add_adapter(LoraConfig(r=RANK, lora_alpha=RANK, init_lora_weights="gaussian", target_modules=["to_q", "to_k", "to_v", "to_out.0"])); cast_training_params(unet, torch.float32)
    P = {n: p for n, p in unet.named_parameters() if p.requires_grad}; print(f"trainable LoRA parameters: {sum(p.numel() for p in P.values())/1e6:.1f} M")
    def reset(seed):
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for n, p in P.items(): p.copy_(torch.zeros_like(p) if "lora_B" in n else (torch.randn(p.shape, generator=g)/RANK).to(p))
    slug = lambda a: a.lower().replace(" + ", "_plus_")
    def train(arm, seed):
        ck = f"{OUT}/ckpt/{slug(arm)}_sd{seed}.pt"; reset(seed); opt = torch.optim.AdamW(P.values(), lr=LR, weight_decay=1e-2); sc = torch.amp.GradScaler(dev, enabled=not BF16); step, log = 0, []
        if os.path.exists(ck):
            s = torch.load(ck, map_location=dev, weights_only=False); step, log = s["step"], s["log"]
            with torch.no_grad(): [P[n].copy_(v) for n, v in s["lora"].items()]
            if step >= STEPS: return
            opt.load_state_dict(s["opt"]); sc.load_state_dict(s["sc"]); print(f"  resumed at step {step}")
        unet.train(); unet.enable_gradient_checkpointing(); t0, s0, run = time.time(), step, 0.
        while step < STEPS:
            r = np.random.default_rng([seed, step]); ids = r.choice(len(TR), BS, replace=False); g = torch.Generator(device=dev).manual_seed(10**6*(seed+1)+step)
            od = [r.permutation(len(TR[i]["name"])) for i in ids]; dr = r.random(BS) < .1
            W = torch.from_numpy(np.stack([weight(arm, TR[i], C["ent"][i].astype(np.float32), o) for i, o in zip(ids, od)])).to(dev)[:, None]
            c = embed(["" if d else prompt(TR[i], o) for i, o, d in zip(ids, od, dr)])
            mu, sd = (torch.from_numpy(C[q][ids].astype(np.float32)).to(dev) for q in ("mean", "std")); z = (mu+sd*torch.randn(mu.shape, generator=g, device=dev))*VS
            e = torch.randn(z.shape, generator=g, device=dev); t = torch.randint(0, 1000, (BS,), generator=g, device=dev)
            for q in opt.param_groups: q["lr"] = LR*min(1, (step+1)/(STEPS/20))
            with amp(): p = unet(ns.add_noise(z, e, t), t, c).sample
            loss = ((p.float()-e)**2*W).mean(); sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(P.values(), 1.0); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); step += 1; run += loss.detach()
            if step % SAVE == 0 or step == STEPS:
                log.append((step, float(run)/((step-1) % SAVE+1))); run = 0.; save_atomic(dict(lora={n: v.detach().cpu() for n, v in P.items()}, opt=opt.state_dict(), sc=sc.state_dict(), step=step, log=log), ck)
                print(f"    step {step:5d}  loss {log[-1][1]:.4f}  about {(time.time()-t0)/(step-s0)*(STEPS-step)/60:.0f} min left for this run", flush=True)
        unet.disable_gradient_checkpointing()
    @torch.no_grad()
    def sample(seed, name):
        unet.eval(); D, Q = [], []; t0 = time.time()
        for s in range(0, len(VA), SBS):
            R = VA[s:s+SBS]; ps = [prompt(r, np.random.default_rng([7, s+j]).permutation(len(r["name"]))) for j, r in enumerate(R)]
            z = torch.stack([torch.randn((4, FS, FS), generator=torch.Generator().manual_seed(10**6*(seed+1)+s+j)) for j in range(len(R))]).to(dev, DTYPE)     # the same noise for every arm
            x = out_size(pipe(ps, guidance_scale=CFG, num_inference_steps=INFER, height=512, width=512, latents=z, output_type="pt").images)
            d = detect(x); d[:, 0] += s; D.append(d); Q.append(features(x))
            if s == 0: np.save(f"{OUT}/det/samples_{name}.npy", (x[:4]*255).byte().cpu().numpy())
        print(f"  sampled {name} in {(time.time()-t0)/60:.1f} min", flush=True); return dict(det=np.concatenate(D), feat=np.concatenate(Q))

    GT = {g: [gt_boxes(r["box"]*np.array([OW/r["W"], OH/r["H"]]*2, np.float32), r["name"], g) for r in VA] for g in RANGES}; RES = {}; BASE = "released checkpoint"
    unet.disable_adapters()
    for s in SEEDS: RES[BASE, s] = cached_npz(f"{OUT}/det/released_sd{s}.npz", lambda: sample(s, f"released_sd{s}"))
    a0, a1 = ap(*match(RES[BASE, 0]["det"], GT["person"], "person")), ap(*match(RES[BASE, 0]["det"], GT["person"], "person", derange(len(VA))))
    print(f"Released GeoDiffusion checkpoint, seed 0: people AP50 {a0:.3f}, shuffled {a1:.3f}, real images {ap(*match(REAL['det'], GT['person'], 'person')):.3f}")
    if a0-a1 < .02 and not SMOKE: raise SystemExit("The released model does not follow the layouts here. Stop and check the setup before training.")
    unet.enable_adapters()
    for n, p in P.items(): p.requires_grad_(True)
    for s in SEEDS:
        for a in ARMS:
            f = f"{OUT}/det/{slug(a)}_sd{s}.npz"
            if not os.path.exists(f): print(f"seed {s} | {a}", flush=True); train(a, s)
            RES[a, s] = cached_npz(f, lambda: sample(s, f"{slug(a)}_sd{s}"))
    allA = [BASE]+ARMS; K = {"KID x 1000": {a: [1000*kid(RES[a, s]["feat"], REAL["feat"]) for s in SEEDS] for a in allA}}
    S = report({k: v["det"] for k, v in RES.items()}, GT, allA, [("importance", "GeoDiffusion"), ("importance", "entropy"), ("importance", "uniform"), ("GeoDiffusion", "uniform"), ("GeoDiffusion + importance", "GeoDiffusion"), ("importance", BASE)],
               {"real images": REAL["det"]}, ("importance", "GeoDiffusion"), K)
    n = min(4, len(VA)); fig, ax = plt.subplots(len(allA)+1, n, figsize=(3.4*n, 2*(len(allA)+1)))
    for i, a in enumerate(["real images"]+allA):
        X = None if i == 0 else np.load(f"{OUT}/det/samples_{'released' if a == BASE else slug(a)}_sd0.npy")
        for j in range(n):
            q = ax[i, j]; q.set_xticks([]); q.set_yticks([])
            if i == 0: q.imshow(Image.fromarray(read(VA[j])).resize((OW, OH)))
            elif j < len(X): q.imshow(X[j].transpose(1, 2, 0))
            for b in GT["person"][j][0][GT["person"][j][1] == 0]: q.add_patch(plt.Rectangle(b[:2], b[2]-b[0], b[3]-b[1], fill=False, ec="orange", lw=1))
        ax[i, 0].set_ylabel(a, fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/figs/samples.png", dpi=130); plt.close(); finish(S)

# ======================= EXPERIMENT 2: token allocation ==================
IMG_H, IMG_W, LH, LW, GH, GW = 256, 512, 32, 64, 16, 32
K, NC, NL, P, VAE_SCALE, T_STEPS, EVAL_T = 128, GH*GW, LH*LW, 2, .18215, 1000, (20, 50, 100, 200)
def t_embed(t, dim):
    h = dim//2; f = torch.exp(-math.log(10000)*torch.arange(h, device=t.device).float()/h)
    a = t.float()[:, None]*f[None]; return torch.cat([a.cos(), a.sin()], -1)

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
    def __init__(self, d, n_cls, nf=8):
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
    def __init__(self, k, d=384, depth=6, heads=6, n_cls=11):
        super().__init__(); self.d = d; self.patch = DynamicPatchify(d, k)
        self.t_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d)); self.layout = LayoutEncoder(d, n_cls)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.nf = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6); self.adaf = nn.Sequential(nn.SiLU(), nn.Linear(d, 2*d))
    def forward(self, z, t, grain, b, c, i, m, drop=None):
        h, pos = self.patch.tokens(z, grain); e = self.t_mlp(t_embed(t, self.d)); ctx, cm = self.layout(b, c, i, m, drop)
        for bl in self.blocks: h = bl(h, e, ctx, cm)
        s, sc = self.adaf(e).chunk(2, -1); return self.patch.unpatchify(mod(self.nf(h), s, sc), pos)
def init_like_original(net):
    for m in net.modules():
        if isinstance(m, nn.Linear): nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    for m in [b.ada[1] for b in net.blocks] + [net.adaf[1], net.patch.out_c, net.patch.out_f]: nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
    return net
def cover(boxes):
    "Share of each latent position covered by the boxes (largest single box)."
    m = np.zeros((LH, LW), np.float32)
    for x0, y0, x1, y1 in boxes/8:
        f = lambda a, b, n: (np.minimum(b, np.arange(1, n+1))-np.maximum(a, np.arange(n))).clip(0, 1); np.maximum(m, np.outer(f(y0, y1, LH), f(x0, x1, LW)), out=m)
    return m
def route(boxes, score):
    "The original router: highest class first, then the blurred field, exactly 128 cells."
    A = np.full((IMG_H, IMG_W), .1, np.float32)
    for i in np.argsort(score, kind="stable"):
        x0, y0, x1, y1 = boxes[i]
        if score[i] >= 1:                                                      # people cover at least one cell
            if x1-x0 < 16: c = (x0+x1)/2; x0, x1 = c-8, c+8
            if y1-y0 < 16: c = (y0+y1)/2; y0, y1 = c-8, c+8
        s = np.s_[max(int(y0), 0):min(int(np.ceil(y1)), IMG_H), max(int(x0), 0):min(int(np.ceil(x1)), IMG_W)]; A[s] = np.maximum(A[s], score[i])
    pool = lambda q: q.reshape(GH, 16, GW, 16).max((1, 3)).ravel(); g = np.zeros(NC, bool)
    g[np.lexsort((-pool(np.maximum(A, gaussian_filter(A, 8))), -pool(A)))[:K]] = True; return g.reshape(GH, GW)

def exp2():
    from diffusers import AutoencoderKL
    N_TR, N_VA, STEPS, BS, SAVE, DDIM = (24, 12, 4, 4, 2, 2) if SMOKE else (6000, 500, 6000, 64, 1000, 50)
    ARMS = {"uniform coarse": (0, "random"), "random": (K, "random"), "entropy (D2iT rule)": (K, "entropy"), "boxes, no priority": (K, "boxes"), "importance": (K, "importance"), "uniform fine": (NC, "random")}
    has = lambda r: r["W"] >= IMG_W and r["H"] >= IMG_H and any(n in ("person", "pedestrian") for n in r["name"])
    (tr, NAMES), (va, _) = load_split("train"), load_split("val"); A = pick(tr, N_TR, has, 0)
    if DATA == "cityscapes": A = (A+A)[:N_TR]                                   # fewer images, so two different crops of each, as in the original study
    nt = len(A); R = A+pick(va, N_VA, has, 1); need_files(R); cid = {n: i+1 for i, n in enumerate(NAMES)}
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(dev).eval().requires_grad_(False)

    # -- one native-resolution 256 x 512 crop per image, around a randomly chosen person
    def crop(k):
        r = R[k]; g = np.random.default_rng([3, k]); pe = [i for i, n in enumerate(r["name"]) if n in ("person", "pedestrian")]; b = r["box"][g.choice(pe)]
        x = int(np.clip((b[0]+b[2])/2-IMG_W/2+g.uniform(-128, 128), 0, r["W"]-IMG_W)); y = int(np.clip((b[1]+b[3])/2-IMG_H/2+g.uniform(-32, 32), 0, r["H"]-IMG_H))
        q = np.clip(r["box"]-[x, y, x, y], 0, [IMG_W, IMG_H]*2); area = lambda z: (z[:, 2]-z[:, 0])*(z[:, 3]-z[:, 1]); ok = np.array([not n.endswith("group") for n in r["name"]], bool) & (area(q) >= .6*area(r["box"])) & (q[:, 2]-q[:, 0] >= 1) & (q[:, 3]-q[:, 1] >= 1)
        cut = (area(q) > 0) & ~ok; n = np.array(r["name"], object)
        return np.asarray(Image.open(r["path"]).convert("RGB").crop((x, y, x+IMG_W, y+IMG_H))), q[ok].astype(np.float32), list(n[ok]), q[cut].astype(np.float32), list(n[cut])
    def build():
        o = collections.defaultdict(list); t0 = time.time(); rng = np.random.default_rng(0)
        with ThreadPoolExecutor(8) as ex, torch.no_grad():
            for s in range(0, len(R), 32):
                Q = list(ex.map(crop, range(s, min(s+32, len(R))))); x = torch.from_numpy(np.stack([q[0] for q in Q])).to(dev).permute(0, 3, 1, 2).float()/127.5-1
                l = [vae.encode(z).latent_dist for z in (x, x.flip(-1))]; o["mean"].append(torch.stack([z.mean for z in l], 1).cpu().numpy().astype(np.float16)); o["std"].append(torch.stack([z.std for z in l], 1).cpu().numpy().astype(np.float16))
                for im, b, n, _, _ in Q:
                    ti = np.array([tier(q) for q in n], np.float32); h = b[:, 3]-b[:, 1] if len(b) else np.zeros(0); e = np.zeros(NC, bool); e[np.argsort(-ent_map(im.astype(np.float32) @ np.array([.299, .587, .114], np.float32), 16).ravel())[:K]] = True
                    w = np.zeros(NC, bool); w[rng.choice(NC, K, replace=False)] = True; b = b.reshape(-1, 4)
                    for k_, v in dict(entropy=e.reshape(GH, GW), random=w.reshape(GH, GW), importance=route(b, ti), boxes=route(b, np.ones(len(b)))).items(): o[k_].append(v[None])
                    for k_, v in dict(vru=b[ti == 1], small=b[(ti == 1) & (h < 48)], obj=b[ti > 0]).items(): o[k_].append(cover(v)[None].astype(np.float16))
                if s//32 % 20 == 0: print(f"  prepared {s}/{len(R)} ({time.time()-t0:.0f}s)", flush=True)
        return {k_: np.concatenate(v) for k_, v in o.items()}
    C = cached_npz(f"{OUT}/cache/crops.npz", build)
    with ThreadPoolExecutor(8) as ex: Q = list(ex.map(crop, range(len(R))))
    MB = min(max(len(q[1]) for q in Q), 96); N = len(Q); box = np.zeros((N, MB, 4), np.float32); cl = np.zeros((N, MB), np.int64); im_ = np.zeros((N, MB), np.float32); mk = im_.copy()
    for k, (_, b, n, _, _) in enumerate(Q):
        o = np.argsort([-tier(q) for q in n], kind="stable")[:MB]; m = len(o)
        if m: box[k, :m] = b[o]/[IMG_W, IMG_H, IMG_W, IMG_H]; cl[k, :m] = [cid[n[i]] for i in o]; im_[k, :m] = [max(tier(n[i]), .1) for i in o]; mk[k, :m] = 1
    G = {k: torch.from_numpy(C[k]).to(dev) for k in ("entropy", "random", "importance", "boxes")}; BOX, CLS, IMP, MSK = (torch.from_numpy(x).to(dev) for x in (box, cl, im_, mk))
    LM, LS, VRU, SMALL, OBJ = (torch.from_numpy(C[k].astype(np.float32)).to(dev) for k in ("mean", "std", "vru", "small", "obj")); tri, vai = torch.arange(nt, device=dev), torch.arange(nt, N, device=dev)
    REG = {"VRU": VRU, "VRU < 48 px": SMALL, "background": (1-OBJ).clamp(0, 1)}; up = lambda g: g[vai].repeat_interleave(2, 1).repeat_interleave(2, 2).float()
    print(f"{nt} training and {N-nt} validation crops, at most {MB} boxes"); COVER = {}
    for k, g in G.items():
        assert (g.flatten(1).sum(1) == K).all(); COVER[k] = [float((up(g)*REG[r][vai]).sum()/REG[r][vai].sum().clamp_min(1e-9)) for r in REG]; print(f"  {k:12s} share given fine tokens: " + ", ".join(f"{r} {c:.1%}" for r, c in zip(REG, COVER[k])))
    ABAR = torch.cumprod(1-torch.linspace(1e-4, 2e-2, T_STEPS, dtype=torch.float64), 0).float().to(dev)
    qs = lambda z, t, e: ABAR[t].sqrt()[:, None, None, None]*z+(1-ABAR[t]).sqrt()[:, None, None, None]*e
    def cond(ids, sig, fl=None):
        g, b = G[sig][ids], BOX[ids]
        if fl is not None:
            f = fl.bool()[:, None, None]; g = torch.where(f, g.flip(-1), g); b = torch.where(f, torch.stack([1-b[..., 2], b[..., 1], 1-b[..., 0], b[..., 3]], -1)*MSK[ids][..., None], b)
        return g, b, CLS[ids], IMP[ids], MSK[ids]
    @torch.no_grad()
    def errors(net, sig):
        o = {r: [[], []] for r in REG}
        for s in range(0, len(vai), 100):
            i = vai[s:s+100]; g = torch.Generator(device=dev).manual_seed(1234+s); z = (LM[i, 0]+LS[i, 0]*torch.randn(LM[i, 0].shape, generator=g, device=dev))*VAE_SCALE; se = 0
            for t_ in EVAL_T:
                e = torch.randn(z.shape, generator=g, device=dev); t = torch.full((len(i),), t_, device=dev)
                with amp(): p = net(qs(z, t, e), t, *cond(i, sig))
                se = se+(p.float()-e).pow(2).mean(1)/len(EVAL_T)
            for r, w in REG.items(): o[r][0] += (se*w[i]).sum((1, 2)).tolist(); o[r][1] += w[i].sum((1, 2)).tolist()
        return o
    slug = lambda a: a.split(" (")[0].replace(", ", "_").replace(" ", "_")
    new = lambda a: PAD2iT(ARMS[a][0], n_cls=len(NAMES)+1).to(dev)
    def train(a, seed):
        done, ck = f"{OUT}/logs/{slug(a)}_sd{seed}.json", f"{OUT}/ckpt/{slug(a)}_sd{seed}.pt"; sig = ARMS[a][1]
        if os.path.exists(done): return json.load(open(done))
        print(f"seed {seed} | {a}", flush=True); torch.manual_seed(seed); net = init_like_original(new(a)); ema = {k: v.detach().clone() for k, v in net.named_parameters()}
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.); sc = torch.amp.GradScaler(dev, enabled=not BF16); step = 0
        if os.path.exists(ck): s = torch.load(ck, map_location=dev, weights_only=False); net.load_state_dict(s["net"]); ema = s["ema"]; opt.load_state_dict(s["opt"]); sc.load_state_dict(s["sc"]); step = s["step"]; print(f"  resumed at step {step}")
        per, ep, g, t0, s0 = nt//BS, -1, torch.Generator(device=dev), time.time(), step
        while step < STEPS:
            if step//per != ep: ep = step//per; order = tri[torch.randperm(nt, generator=g.manual_seed(10**6*(seed+1)+ep), device=dev)]
            ids = order[(step%per)*BS:(step%per+1)*BS]; g.manual_seed(10**9*(seed+1)+step); fl = (torch.rand(BS, generator=g, device=dev) < .5).long()
            mu, sd = LM[ids, fl], LS[ids, fl]; z = (mu+sd*torch.randn(mu.shape, generator=g, device=dev))*VAE_SCALE; t = torch.randint(0, T_STEPS, (BS,), generator=g, device=dev)
            e = torch.randn(z.shape, generator=g, device=dev); dr = torch.rand(BS, generator=g, device=dev) < .1
            for q in opt.param_groups: q["lr"] = 1e-4*min(1, (step+1)/(1 if SMOKE else 1000))
            with amp(): p = net(qs(z, t, e), t, *cond(ids, sig, fl), drop=dr)
            sc.scale((p.float()-e).pow(2).mean()).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                d = min(.9999, (1+step)/(10+step)); [ema[k].lerp_(v, 1-d) for k, v in net.named_parameters()]
            step += 1
            if step % SAVE == 0 or step == STEPS:
                save_atomic(dict(net=net.state_dict(), ema=ema, opt=opt.state_dict(), sc=sc.state_dict(), step=step), ck); print(f"    step {step:5d}  about {(time.time()-t0)/(step-s0)*(STEPS-step)/60:.0f} min left for this run", flush=True)
        net.load_state_dict({**net.state_dict(), **ema}); r = errors(net.eval(), sig); dump_json(r, done); return r
    ERR = {(a, s): train(a, s) for s in SEEDS for a in ARMS}
    @torch.no_grad()
    def sample(a, seed):
        s = torch.load(f"{OUT}/ckpt/{slug(a)}_sd{seed}.pt", map_location=dev, weights_only=False); net = new(a).eval(); net.load_state_dict({**s["net"], **s["ema"]}); D, seq = [], torch.linspace(0, T_STEPS-1, DDIM).long().flip(0).tolist()
        for b in range(0, len(vai), 32):
            i = vai[b:b+32]; B = len(i); z = torch.randn((B, 4, LH, LW), generator=torch.Generator(device=dev).manual_seed(1000*seed+b), device=dev); c = [torch.cat([x, x]) for x in cond(i, ARMS[a][1])]; dr = torch.arange(2*B, device=dev) >= B
            for n, t_ in enumerate(seq):
                with amp(): o = net(torch.cat([z, z]), torch.full((2*B,), t_, device=dev), *c, drop=dr).float()
                e = o[B:]+2.0*(o[:B]-o[B:]); al, an = ABAR[t_], ABAR[seq[n+1]] if n+1 < len(seq) else torch.ones((), device=dev); z = an.sqrt()*((z-(1-al).sqrt()*e)/al.sqrt()).clamp(-4, 4)+(1-an).sqrt()*e
            x = torch.cat([(vae.decode(q/VAE_SCALE).sample.clamp(-1, 1)+1)/2 for q in z.split(16)]); d = detect(x); d[:, 0] += b; D.append(d)
        print(f"  sampled {a}, seed {seed}", flush=True); return dict(det=np.concatenate(D))
    DET = {(a, s): cached_npz(f"{OUT}/det/{slug(a)}_sd{s}.npz", lambda: sample(a, s))["det"] for s in SEEDS for a in ARMS}
    def real():
        D = []
        for b in range(nt, N, 8): d = detect(torch.from_numpy(np.stack([q[0] for q in Q[b:b+8]])).to(dev).permute(0, 3, 1, 2).float()/255); d[:, 0] += b-nt; D.append(d)
        return dict(det=np.concatenate(D))
    REAL = cached_npz(f"{OUT}/det/real.npz", real)["det"]
    def gt(q, g):                                                               # objects cut by the crop edge are ignored
        b, ig = gt_boxes(q[1], q[2], g); c, _ = gt_boxes(q[3], q[4], g); return np.concatenate([b, c]), np.concatenate([ig, np.full(len(c), 2)])
    GT = {g: [gt(q, g) for q in Q[nt:]] for g in RANGES}
    X = {(a, r): np.array([[ERR[a, s][r][0] for s in SEEDS], [ERR[a, s][r][1] for s in SEEDS]]) for a in ARMS for r in REG}; pool = lambda a, r, i=slice(None): X[a, r][0][:, i].sum(1)/np.maximum(X[a, r][1][:, i].sum(1), 1e-9)
    print("\nNoise-prediction error, lower is better\n" + f"{'arm':26s}" + "".join(f"{r:>20s}" for r in REG))
    for a in ARMS: print(f"{a:26s}" + "".join(f"{pool(a, r).mean():>11.4f} ± {pool(a, r).std(ddof=1):.4f}" for r in REG))
    CON = [("importance", b) for b in ("entropy (D2iT rule)", "boxes, no priority", "random", "uniform coarse")] + [("uniform fine", "uniform coarse")]; EC = {}; rng = np.random.default_rng(0); I = [rng.integers(0, N-nt, N-nt) for _ in range(50 if SMOKE else 2000)]
    for a, b in CON:
        for r in REG:
            d = pool(a, r)-pool(b, r); m, lo, hi = t_ci(d); bl, bh = np.percentile([(pool(a, r, i)-pool(b, r, i)).mean() for i in I], [2.5, 97.5]); EC[f"{a} - {b} | {r}"] = dict(mean=float(m), seeds=d.tolist(), t_ci=[lo, hi], boot_ci=[bl, bh])
            print(f"{a+' - '+b:46s}{r:14s}{m:>+9.4f}   {' '.join(f'{x:+.4f}' for x in d):28s}[{lo:+.4f}, {hi:+.4f}]  images [{bl:+.4f}, {bh:+.4f}]")
    S = report(DET, GT, list(ARMS), CON, {"real crops": REAL}, ("importance", "entropy (D2iT rule)"), {}); S.update(error={a: {r: pool(a, r).tolist() for r in REG} for a in ARMS}, error_contrasts=EC, coverage=COVER); finish(S)

if __name__ == "__main__": exp1() if EXP == "1" else exp2()
