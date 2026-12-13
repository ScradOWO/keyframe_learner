"""Data for the Keyframe Memory Atlas page: the real saved memories as one JSON. Reads only saved files.
Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.

  .venv/bin/python scripts/memory_atlas.py [OUT]   (default datasets/atlas/memory.json)

VOC: datasets/voc/feats/memory.bin; non-calibration train crops give each keyframe its members and thumbnails (the exact
square crops DINOv2 saw), test crops give per-class accuracy. Map axes: the two directions that best separate the class
centres of the anchors. COCO: memory_inc1..4.bin give each keyframe's birth task and check that frozen records stay
byte-identical.
"""
import base64, hashlib, io, json, os, struct, sys
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.environ["KF_DATA"] = os.path.join(REPO, "datasets", "voc")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from PIL import Image
import coco_detect as cd, coco_feats as cf
from memory_format import read_patches

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "datasets", "atlas", "memory.json")
VOC = os.path.join(REPO, "datasets", "voc")
meta = json.load(open(f"{VOC}/feats/meta.json"))
NAMES = [meta["names"][str(c)] for c in meta["cats"]]
m = cd.load_memory(f"{VOC}/feats/memory.bin")
raw = read_patches(open(f"{VOC}/feats/memory.bin", "rb").read())[1]
lab = m["label"]; K = len(lab)


def members(name, obj):
    """Each non-calibration crop's cheapest keyframe of its own class (objects) or of background."""
    X, r = cd.read(name); keep = ~cd.is_cal(r)
    X, r = cd.normalize(X[keep]), r[keep]
    B = cd.bits(m, X)
    y = r[:, 5].astype(int)
    mask = torch.as_tensor(lab[None, :] == (y[:, None] if obj else cd.BG), device=B.device)
    b, j = torch.where(mask, B, cd.INF).min(1)
    return r, j.cpu().numpy(), b.cpu().numpy()


rg, jg, bg_ = members("train_gt", True)
rb, jb, bb_ = members("train_bg", False)
ims = {im["id"]: im["file_name"] for im in json.load(open(f"{VOC}/annotations/instances_val2017.json"))["images"]}


def thumb(row):
    """Recreate a small sRGB crop for the selected training example."""
    img = Image.open(f"{VOC}/val2017/{ims[int(row[0])]}").convert("RGB")
    buf = io.BytesIO(); Image.fromarray(cf.crop_u8(img, row[1:5], side=72)).save(buf, "JPEG", quality=70)
    return base64.b64encode(buf.getvalue()).decode()


def pick(rows, j, b, k, n=4):
    """The keyframe's n cheapest members, one crop per image, and its member count."""
    idx = np.where(j == k)[0]; idx = idx[np.argsort(b[idx])]
    out, seen = [], set()
    for i in idx:
        if int(rows[i, 0]) in seen: continue
        seen.add(int(rows[i, 0])); out.append(thumb(rows[i]))
        if len(out) == n: break
    return out, len(idx)


mu = m["mu"].cpu().numpy()
C = np.stack([mu[lab == l].mean(0) for l in sorted(set(lab))])
Vt = np.linalg.svd(C - C.mean(0), full_matrices=False)[2][:2]
xy = (mu - C.mean(0)) @ Vt.T
tot = ((mu - mu.mean(0)) ** 2).sum(); ev = [float((((mu - mu.mean(0)) @ v) ** 2).sum() / tot) for v in Vt]
nrm = mu / np.linalg.norm(mu, axis=1, keepdims=True); cos = nrm @ nrm.T; np.fill_diagonal(cos, -2)

G, g = cd.read("test_gt"); Lc, Bc = cd.class_bits(m, cd.normalize(G)); yt = g[:, 5].astype(int)
pred = Lc[:, :20].argmin(1); acc = []
for c in range(20):
    s = yt == c; conf = np.bincount(pred[s], minlength=20); conf[c] = 0
    acc.append(dict(n=int(s.sum()), acc=float((pred[s] == c).mean()), bg=float((Bc[s] < Lc[s, :20].min(1)).mean()), confused=NAMES[int(conf.argmax())]))
overall = float((pred == yt).mean())

kfs = []
for k in range(K):
    obj = lab[k] != cd.BG
    th, n = pick(rg, jg, bg_, k) if obj else pick(rb, jb, bb_, k)
    r = len(raw[k][5]); near = [int(i) for i in np.argsort(-cos[k])[:3]]
    kfs.append(dict(c=int(lab[k]) if obj else -1, x=float(xy[k, 0]), y=float(xy[k, 1]), share=float(2 ** -raw[k][3]), n=int(n), r=r,
                    s2=float(raw[k][1]), lam=[float(v) for v in raw[k][5]], bytes=(768 * (1 + r) + r + 3) * 2, near=near,
                    nearcos=[float(cos[k, i]) for i in near], th=th))


def recs(path):
    """(label, sha1 of the record) per keyframe of a KFM1 file, and the file size."""
    data = open(path, "rb").read(); _, count, dim = struct.unpack_from("<4sII", data); off = 12; out = []
    for _ in range(count):
        label, rank = struct.unpack_from("<II", data, off); size = 8 + 12 + 4 * dim + 4 * rank + 4 * rank * dim
        out.append((label, hashlib.sha1(data[off:off + size]).hexdigest())); off += size
    assert off == len(data)
    return out, len(data)


cmeta = json.load(open(os.path.join(REPO, "datasets", "coco", "feats", "meta.json"))); CN = [cmeta["names"][str(c)] for c in cmeta["cats"]]
born, tasks = {}, []
for t in range(1, 5):
    rs, size = recs(os.path.join(REPO, "datasets", "coco", "feats", f"memory_inc{t}.bin")); hs = {h for _, h in rs}
    kept = sum(1 for h in born if h in hs)
    for l, h in rs: born.setdefault(h, (t, l))
    tasks.append(dict(t=t, keyframes=len(rs), bytes=size, earlier=len([h for h in born if born[h][0] < t]), earlier_identical=kept))
per = {}
for h, (t, l) in born.items(): per.setdefault(l, [0, 0, 0, 0])[t - 1] += 1

assert len(kfs) == K and all(k["n"] > 0 for k in kfs)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(dict(names=NAMES, ev=ev, overall=overall, acc=acc, kfs=kfs, train_crops=int(len(rg)), bg_crops=int(len(rb)), test_crops=int(len(g)),
               coco=dict(tasks=tasks, classes=[dict(name=("background" if l == 80 else CN[l]), born=v) for l, v in sorted(per.items())])), open(OUT, "w"))
print(K, "keyframes, test accuracy", f"{overall:.3f}", "->", OUT, os.path.getsize(OUT) // 1024, "KB"); print(tasks)
