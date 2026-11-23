import colorsys, io, json, threading, time, webbrowser
from pathlib import Path

import faiss
import numpy as np
import requests
import torch
from fastapi.concurrency import run_in_threadpool
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
from torchvision import models, transforms

BASE = Path(__file__).parent
IMG_DIR = BASE / "static" / "products"
CACHE = BASE / "features.npz"

IMG_DIR.mkdir(parents=True, exist_ok=True)
(BASE / "templates").mkdir(exist_ok=True)

app = FastAPI(title="Visual Product Similarity Search")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
templates = Jinja2Templates(directory=BASE / "templates")

# ---------- Feature extractor (ResNet50, 2048-d embeddings) ----------
device = "cuda" if torch.cuda.is_available() else "cpu"
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
model.fc = torch.nn.Identity()
model.eval().to(device)
prep = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@torch.no_grad()
def embed(img: Image.Image) -> np.ndarray:
    x = prep(img.convert("RGB")).unsqueeze(0).to(device)
    v = model(x).cpu().numpy().astype("float32")
    faiss.normalize_L2(v)  # cosine similarity via inner product
    return v


# ---------- Explanation helpers (colour analysis) ----------
def color_feat(img: Image.Image) -> np.ndarray:
    """64-bin colour histogram (4 levels per R,G,B), sums to 1."""
    a = np.asarray(img.convert("RGB").resize((64, 64))) // 64
    idx = a[..., 0] * 16 + a[..., 1] * 4 + a[..., 2]
    return np.bincount(idx.ravel(), minlength=64).astype("float32") / idx.size


def color_name(img: Image.Image) -> str:
    """Dominant colour name from the centre of the image."""
    a = np.asarray(img.convert("RGB").resize((32, 32)))[8:24, 8:24].reshape(-1, 3).mean(0) / 255
    h, sat, v = colorsys.rgb_to_hsv(*a)
    h *= 360
    if v < 0.2: return "black"
    if sat < 0.15: return "white" if v > 0.8 else "gray"
    if h < 15 or h >= 345: return "red"
    if h < 45: return "brown" if v < 0.6 else "orange"
    if h < 70: return "yellow"
    if h < 170: return "green"
    if h < 200: return "cyan"
    if h < 260: return "blue"
    if h < 300: return "purple"
    return "pink"


def explain(score: float, color_sim: float, qname: str, rname: str) -> list:
    level = ("very strong" if score >= 0.85 else "strong" if score >= 0.70
             else "moderate" if score >= 0.50 else "weak")
    why = [f"{level.capitalize()} visual match: the CNN found similar shapes/textures/patterns ({score * 100:.1f}%)"]
    if qname == rname and color_sim >= 0.4:
        why.append(f"Similar colours: both are mostly {qname}")
    elif color_sim >= 0.6:
        why.append("Similar overall colour distribution")
    elif color_sim < 0.3:
        why.append("Colours differ - the match comes from shape/texture, not colour")
    else:
        why.append(f"Partly similar colours (query: {qname}, result: {rname})")
    return why


# ---------- Build catalogue + FAISS indexes ----------
meta_json = json.loads((BASE / "products.json").read_text()) if (BASE / "products.json").exists() else []
meta = {m["file"]: m for m in meta_json}


def is_valid_image(p: Path) -> bool:
    try:
        with Image.open(p) as im:
            im.verify()
        return True
    except Exception:
        print(f"Skipping unreadable image: {p.name}")
        return False


files = sorted(p.name for p in IMG_DIR.glob("*")
               if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and is_valid_image(p))
catalogue = [{"file": f, "name": meta.get(f, {}).get("name", Path(f).stem),
              "category": meta.get(f, {}).get("category", "")} for f in files]

col_feats = np.array([color_feat(Image.open(IMG_DIR / f)) for f in files]) if files else np.zeros((0, 64), "float32")
col_names = [color_name(Image.open(IMG_DIR / f)) for f in files]

print(f"Catalogue folder: {IMG_DIR} -> {len(files)} images found")

if CACHE.exists() and list(np.load(CACHE, allow_pickle=True)["files"]) == files:
    feats = np.load(CACHE)["feats"]
else:
    feats = np.vstack([embed(Image.open(IMG_DIR / f)) for f in files]) if files else np.zeros((0, 2048), "float32")
    np.savez(CACHE, feats=feats, files=np.array(files))

DIM = 2048
flat = faiss.IndexFlatIP(DIM)                              # exact (for benchmark)
hnsw = faiss.IndexHNSWFlat(DIM, 32, faiss.METRIC_INNER_PRODUCT)  # approximate NN
if len(feats):
    flat.add(feats)
    hnsw.add(feats)


# ---------- Routes ----------
@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {"count": len(catalogue)})


@app.post("/search")
async def search(image: UploadFile = File(None), url: str = Form(""), text: str = Form(""), k: int = Form(5)):
    t0 = time.perf_counter()
    try:
        if image is not None and image.filename:
            img = Image.open(io.BytesIO(await image.read()))
        elif url:
            r = await run_in_threadpool(requests.get, url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content))
        else:
            raise HTTPException(400, "Provide an image file or URL")
    except HTTPException:
        raise
    except Exception as e:
        print(f"Search error: {type(e).__name__}: {e}")
        raise HTTPException(400, f"Could not read the image ({type(e).__name__}: {e})")
    if not catalogue:
        raise HTTPException(400, "Catalogue is empty - add images to static/products/")

    q = embed(img)
    qcol, qname = color_feat(img), color_name(img)
    n = min(len(catalogue), 100 if text else k)
    scores, ids = hnsw.search(q, n)

    words = text.lower().split()
    results = []
    for s, i in zip(scores[0], ids[0]):
        if i < 0:
            continue
        p = catalogue[i]
        if words and not all(w in f"{p['name']} {p['category']}".lower() for w in words):
            continue  # text filter refinement
        csim = float(np.minimum(qcol, col_feats[i]).sum())
        results.append({**p, "score": round(float(s), 4), "image": f"/static/products/{p['file']}",
                        "why": explain(float(s), csim, qname, col_names[i])})
        if len(results) == k:
            break
    return {"results": results, "query_color": qname, "time_ms": round((time.perf_counter() - t0) * 1000, 2)}


@app.get("/benchmark")
def benchmark(queries: int = 50):
    """Compare exact (Flat) vs approximate (HNSW) search latency on this catalogue."""
    if not len(feats):
        raise HTTPException(400, "Catalogue is empty")
    qs = feats[np.random.randint(0, len(feats), queries)]
    out = {"catalogue_size": len(feats)}
    for name, idx in (("flat_exact", flat), ("hnsw_approx", hnsw)):
        t0 = time.perf_counter()
        for q in qs:
            idx.search(q[None], 5)
        out[name + "_avg_ms"] = round((time.perf_counter() - t0) * 1000 / queries, 4)
    return out


if __name__ == "__main__":
    import uvicorn
    threading.Timer(2.0, lambda: webbrowser.open("http://127.0.0.1:8000")).start()  # opens default browser
    uvicorn.run(app, host="127.0.0.1", port=8000)