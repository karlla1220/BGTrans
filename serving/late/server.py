"""HTTP wrapper for ColBERT-style multi-vector models via sentence-transformers MultiVectorEncoder (pplx-embed-v2-late-9b, EVIE-4.5B).
POST /v1/queries   {"texts": [...], "dim": int?, "encoding": "float"|"base64"}  -> per-query [n_tokens x D]
POST /v1/documents {"texts": [...]} or {"images": [url|data-uri|path]}           -> per-doc   [n_tokens x D]  (no mixing text+image)
POST /v1/score     {"queries": [...], "texts": [...]|"images": [...], "dim"?}    -> MaxSim matrix
dim: Prefix-MRL truncation + renormalize (EVIE only). encoding=base64: little-endian float16 bytes + shape.
"""
import base64, json, os, threading
import torch, uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import MultiVectorEncoder
from transformers.image_utils import load_image

MODEL = os.environ["MODEL"]
NAME = os.environ.get("NAME", MODEL.split("/")[-1])
MAX_ITEMS = 64
model = MultiVectorEncoder(MODEL, device="cuda", revision=os.environ.get("REV"),
                           processor_kwargs=json.loads(os.environ.get("PROCESSOR_KWARGS", "null")), model_kwargs={"dtype": torch.bfloat16, "device_map": "cuda"})
def keep_text_docs(tpl):
    # Vultron's repo template swaps every non-query input for the image prompt, silently dropping document text.
    old = "{%- else -%}\n{{- '<|im_start|>"
    assert tpl.count(old) == 1, "Vultron chat template changed"
    return tpl.replace(old, "{%- elif ns.text -%}\n{{- ns.text -}}\n" + old)

if MODEL.startswith("vultr/"):
    # shortcut: raw text is our choice, the model card calls text-only retrieval out of scope
    templates = model[0].processor.chat_template
    templates["sentence_transformers"] = keep_text_docs(templates["sentence_transformers"])
print("param dtype:", next(model.parameters()).dtype, flush=True)
lock = threading.Lock()  # one GPU model; serialize requests
app = FastAPI()

class Q(BaseModel):
    texts: list[str]
    dim: int | None = None
    encoding: str = "float"
class D(BaseModel):
    texts: list[str] | None = None
    images: list[str] | None = None
    dim: int | None = None
    encoding: str = "float"
class S(BaseModel):
    queries: list[str]
    texts: list[str] | None = None
    images: list[str] | None = None
    dim: int | None = None

def check(n):
    if not 0 < n <= MAX_ITEMS:
        raise HTTPException(400, f"need 1..{MAX_ITEMS} items")

def docs_in(texts, images):
    if (texts is None) == (images is None):
        raise HTTPException(400, "give exactly one of texts / images")
    check(len(texts or images))
    if texts is not None:
        if not all(t.strip() for t in texts):
            raise HTTPException(400, "empty text")
        return texts
    try:
        return [load_image(s).convert("RGB") for s in images]
    except Exception as e:
        raise HTTPException(400, f"bad image: {e}")

def trunc(embs, dim):
    embs = [e.float() for e in embs]
    return embs if not dim else [torch.nn.functional.normalize(e[..., :dim], dim=-1) for e in embs]

def pack(embs, encoding):
    out = []
    for t in embs:
        t = t.float().cpu()
        if encoding == "base64":
            out.append({"shape": list(t.shape), "dtype": "float16",
                        "data": base64.b64encode(t.half().numpy().tobytes()).decode()})
        else:
            out.append({"shape": list(t.shape), "embedding": t.tolist()})
    return {"model": MODEL, "data": out}

@app.get("/health")
def health(): return {"ok": True}

@app.get("/v1/models")
def models(): return {"data": [{"id": NAME, "root": MODEL}]}

@app.post("/v1/queries")
def queries(r: Q):
    check(len(r.texts))
    with lock, torch.inference_mode():
        return pack(trunc(model.encode_query(r.texts), r.dim), r.encoding)

@app.post("/v1/documents")
def documents(r: D):
    d = docs_in(r.texts, r.images)
    with lock, torch.inference_mode():
        return pack(trunc(model.encode_document(d, batch_size=1), r.dim), r.encoding)

@app.post("/v1/score")
def score(r: S):
    check(len(r.queries)); d = docs_in(r.texts, r.images)
    with lock, torch.inference_mode():
        q = trunc(model.encode_query(r.queries), r.dim)
        e = trunc(model.encode_document(d, batch_size=1), r.dim)
        return {"model": MODEL, "scores": model.similarity(q, e).float().cpu().tolist()}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
