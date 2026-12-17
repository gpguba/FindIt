"""Export Find It's Live-mode models and the reference data the Java tests check against.

  YOLOE-26 (detection-only, built from the yoloe-26 YAML + the released -seg weights)
    -> yoloe-26{n,s}-det.onnx   inputs: images [1,3,640,480] (portrait, RGB 0..1, letterboxed)
                                         txt    [1,16,512]   raw MobileCLIP2 text features
                                                             (the model's RepRTA head runs inside)
                                output:  out    [1,A,4+16]   x1,y1,x2,y2 in input pixels + sigmoid score
                                                             per class slot (NMS-free one-to-one head)
  MobileCLIP2-B text encoder (Ultralytics' TorchScript) -> mobileclip2-text-int8.onnx
                                inputs: tokens [N,77] int64 (OpenAI CLIP BPE) -> embeds [N,512]
  live-reference.json + coco-cats.rgb: tokenizer ids, embeddings and boxes for the Java tests.

Run: python tools/export_live.py OUT_DIR
"""
import json
import os
import struct
import sys
import urllib.request

import numpy as np
import torch

OUT = sys.argv[1] if len(sys.argv) > 1 else "live-models"
H, W, MAXC = 640, 480, 16          # portrait input; class slots in the exported graph
CONF, NMS_IOU = 0.25, 0.7
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False)

from ultralytics import YOLOE                       # noqa: E402
from ultralytics.nn.modules.head import Detect     # noqa: E402
from ultralytics.nn.text_model import build_text_model  # noqa: E402


# ---------------------------------------------------------------- shared with the Java code
def bilinear_resize(img, ow, oh):
    """HWC uint8 -> HWC float32 (0..255). Pixel-centre bilinear, same maths as ImageOps.java."""
    ih, iw = img.shape[:2]
    sx, sy = np.float32(iw / ow), np.float32(ih / oh)
    fx = np.clip((np.arange(ow, dtype=np.float32) + np.float32(0.5)) * sx - np.float32(0.5), 0, iw - 1)
    fy = np.clip((np.arange(oh, dtype=np.float32) + np.float32(0.5)) * sy - np.float32(0.5), 0, ih - 1)
    x0 = np.floor(fx).astype(np.int64); x1 = np.minimum(x0 + 1, iw - 1); wx = (fx - x0).astype(np.float32)
    y0 = np.floor(fy).astype(np.int64); y1 = np.minimum(y0 + 1, ih - 1); wy = (fy - y0).astype(np.float32)
    f = img.astype(np.float32)
    top = f[y0][:, x0] * (1 - wx)[None, :, None] + f[y0][:, x1] * wx[None, :, None]
    bot = f[y1][:, x0] * (1 - wx)[None, :, None] + f[y1][:, x1] * wx[None, :, None]
    return top * (1 - wy)[:, None, None] + bot * wy[:, None, None]


def letterbox(img):
    """HWC uint8 RGB -> (CHW float32 0..1 [3,H,W], scale, padx, pady)."""
    ih, iw = img.shape[:2]
    s = min(W / iw, H / ih)
    nw, nh = int(iw * s + 0.5), int(ih * s + 0.5)
    px, py = (W - nw) // 2, (H - nh) // 2
    canvas = np.full((H, W, 3), 114.0, np.float32)
    canvas[py:py + nh, px:px + nw] = bilinear_resize(img, nw, nh)
    return (canvas / 255.0).transpose(2, 0, 1).astype(np.float32), s, px, py


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def postprocess(out, n, s, px, py, iw, ih):
    """out [A, 4+MAXC] -> boxes in source pixels, best class per anchor, conf + class-wise NMS."""
    sc = out[:, 4:4 + n]
    cls = sc.argmax(1)
    conf = sc[np.arange(len(sc)), cls]
    keep = np.where(conf >= CONF)[0]
    keep = keep[np.argsort(-conf[keep], kind="stable")][:300]
    dets = []
    for a in keep:
        x1, y1, x2, y2 = out[a, :4]
        b = [float((x1 - px) / s), float((y1 - py) / s), float((x2 - px) / s), float((y2 - py) / s)]
        b = [min(max(b[0], 0), iw), min(max(b[1], 0), ih), min(max(b[2], 0), iw), min(max(b[3], 0), ih)]
        if any(d["cls"] == int(cls[a]) and iou(d["box"], b) > NMS_IOU for d in dets):
            continue
        dets.append({"cls": int(cls[a]), "score": float(conf[a]), "box": b})
        if len(dets) >= 100:
            break
    return dets


# ---------------------------------------------------------------- text encoder
print("== text encoder")
tm = build_text_model("mobileclip2:b", device="cpu")
import clip  # noqa: E402  (installed by ultralytics for the tokenizer)

enc = tm.encoder.eval()
# Ultralytics' mobileclip2_b.ts is traced and frozen (weights are graph constants, no
# state dict) and its traced attention can't be converted to ONNX. Take the same
# weights from Apple's MobileCLIP2-B release in open_clip format (timm on Hugging
# Face), rebuild the text tower eagerly, and prove it matches the frozen model below.
from huggingface_hub import hf_hub_download, list_repo_files  # noqa: E402

repo = "timm/MobileCLIP2-B-OpenCLIP"
files = list_repo_files(repo)
print("hf files:", files)
wfile = next(f for f in files if f.endswith(".safetensors")) if any(f.endswith(".safetensors") for f in files) \
    else next(f for f in files if f.endswith(".bin"))
wpath = hf_hub_download(repo, wfile)
# The weights are under Apple's Machine Learning Research Model licence: ship it with the
# derivative (the int8 ONNX encoder) and say what was changed.
lic = None
for lrepo in (repo, "apple/MobileCLIP2-B"):
    try:
        if "LICENSE" in list_repo_files(lrepo):
            lic = open(hf_hub_download(lrepo, "LICENSE"), encoding="utf-8").read()
            break
    except Exception as e:  # noqa: BLE001
        print("licence lookup", lrepo, e)
assert lic, "MobileCLIP2 licence text not found"
with open(os.path.join(OUT, "MobileCLIP2-LICENSE.txt"), "w", encoding="utf-8") as f:
    f.write("mobileclip2-text-int8.onnx is a Model Derivative of Apple's MobileCLIP2-B (text tower only),\n"
            "from https://huggingface.co/" + repo + ". Modifications: the text encoder was rebuilt\n"
            "and exported to ONNX, and its weights were converted to 8-bit (int8 matrices with per-column\n"
            "scales, uint8 token table). Apple Machine Learning Research Model is licensed under the Apple\n"
            "Machine Learning Research Model License Agreement, reproduced below.\n\n" + lic)
if wpath.endswith(".safetensors"):
    from safetensors.torch import load_file  # noqa: E402
    full = load_file(wpath)
else:
    full = torch.load(wpath, map_location="cpu", weights_only=True)
sd = {k: v.float() for k, v in full.items() if not k.startswith("visual.")}
print("open_clip text tensors:")
for k, v in list(sd.items())[:40]:
    print(f"  {k} {tuple(v.shape)}")
print(f"  ... {len(sd)} total")


class TextEncoder(torch.nn.Module):
    """Plain CLIP text transformer (open_clip layout) rebuilt from the weights, with
    attention written out so the ONNX exporter sees static ranks. All weights are
    registered parameters (linear weights pre-transposed) so they export as
    initializers that ONNX Runtime's quantizer can turn into int8."""

    LINEAR = ("attn.in_proj_weight", "attn.out_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")

    def __init__(self, sd, quick_gelu=False):
        super().__init__()
        key = next(k for k in sd if k.endswith("token_embedding.weight"))
        p = key[: -len("token_embedding.weight")]
        self.quick = quick_gelu
        self.prm = torch.nn.ParameterDict()
        for k, v in sd.items():
            if not k.startswith(p):
                continue
            name = k[len(p):]
            if name.endswith(self.LINEAR):
                v = v.t().contiguous()                       # [in, out] so x @ W
            self.prm[name.replace(".", "__")] = torch.nn.Parameter(v.clone(), requires_grad=False)
        if not self.has("text_projection"):          # newer open_clip: nn.Linear instead of a matrix
            self.prm["text_projection"] = torch.nn.Parameter(sd[p + "text_projection.weight"].t().contiguous(), requires_grad=False)
        self.width = self.w("token_embedding.weight").shape[1]
        self.layers = 0
        while f"transformer__resblocks__{self.layers}__ln_1__weight" in self.prm:
            self.layers += 1
        self.heads = max(1, self.width // 64)
        print(f"text encoder: prefix '{p}', width {self.width}, layers {self.layers}, heads {self.heads}, "
              f"proj {tuple(self.w('text_projection').shape)}, {len(self.prm)} tensors")

    def w(self, name):
        return self.prm[name.replace(".", "__")]

    def has(self, name):
        return name.replace(".", "__") in self.prm

    def ln(self, x, name):
        return torch.nn.functional.layer_norm(x, (self.width,), self.w(name + ".weight"), self.w(name + ".bias"))

    def forward(self, tokens):
        n, ctx = tokens.shape
        x = self.w("token_embedding.weight")[tokens] + self.w("positional_embedding")[:ctx]
        mask = torch.full((ctx, ctx), float("-inf")).triu(1)
        hd = self.width // self.heads
        for i in range(self.layers):
            b = f"transformer.resblocks.{i}."
            h = self.ln(x, b + "ln_1")
            qkv = h @ self.w(b + "attn.in_proj_weight") + self.w(b + "attn.in_proj_bias")
            q, k, v = qkv.split(self.width, dim=-1)
            q = q.reshape(n, ctx, self.heads, hd).transpose(1, 2)
            k = k.reshape(n, ctx, self.heads, hd).transpose(1, 2)
            v = v.reshape(n, ctx, self.heads, hd).transpose(1, 2)
            att = (q @ k.transpose(-1, -2)) / (hd ** 0.5) + mask
            o = (att.softmax(-1) @ v).transpose(1, 2).reshape(n, ctx, self.width)
            o = o @ self.w(b + "attn.out_proj.weight") + self.w(b + "attn.out_proj.bias")
            if self.has(b + "ls_1.gamma"):
                o = o * self.w(b + "ls_1.gamma")
            x = x + o
            h = self.ln(x, b + "ln_2")
            h = h @ self.w(b + "mlp.c_fc.weight") + self.w(b + "mlp.c_fc.bias")
            h = h * torch.sigmoid(1.702 * h) if self.quick else torch.nn.functional.gelu(h)
            h = h @ self.w(b + "mlp.c_proj.weight") + self.w(b + "mlp.c_proj.bias")
            if self.has(b + "ls_2.gamma"):
                h = h * self.w(b + "ls_2.gamma")
            x = x + h
        x = self.ln(x, "ln_final")
        pooled = x[torch.arange(n), tokens.argmax(-1)]
        out = pooled @ self.w("text_projection")
        return out / out.norm(dim=-1, keepdim=True)


dummy_tok = clip.tokenize(["a photo of a cat", "remote"], truncate=True).long()   # int64 input in ONNX
probe = clip.tokenize(["cat", "red car", "a photo of keys", "traffic light"], truncate=True)
ts_out = enc(probe).float()
best = None
for quick in (False, True):
    te = TextEncoder(sd, quick).eval()
    c = torch.nn.functional.cosine_similarity(te(probe), ts_out).min().item()
    print(f"rebuilt encoder (quick_gelu={quick}) vs TorchScript: min cos {c:.6f}")
    if best is None or c > best[0]:
        best = (c, te)
assert best[0] > 0.9999, "rebuilt text encoder doesn't reproduce the TorchScript one"
text_fp32 = os.path.join(OUT, "mobileclip2-text.onnx")
torch.onnx.export(best[1], (dummy_tok,), text_fp32, input_names=["tokens"], output_names=["embeds"],
                  dynamic_axes={"tokens": {0: "n"}, "embeds": {0: "n"}}, opset_version=17, dynamo=False)
import onnx  # noqa: E402
from onnx import helper, numpy_helper  # noqa: E402


def weight_only_int8(src, dst):
    """8-bit weights, fp32 maths. Dynamic int8 activations wreck CLIP text towers (a few
    channels carry huge outliers), so only the stored weights shrink:
      MatMul weights  -> int8, symmetric per output column; Cast + Mul back to fp32
      token table     -> uint8 per tensor, Gather on the 8-bit table, then Cast/Sub/Mul the rows
    Cast + Mul rather than DequantizeLinear: newer ONNX Runtimes fuse DequantizeLinear->MatMul
    into MatMulNBits with 8-bit activations, which is the accuracy loss we're avoiding.
    On constant inputs the runtime folds Cast + Mul back to fp32 weights at load."""
    F = onnx.TensorProto.FLOAT
    m = onnx.load(src)
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    users = {}
    for n in g.node:
        for i in n.input:
            users[i] = users.get(i, 0) + 1
    front, done = [], {"matmul": 0, "gather": 0}
    for n in list(g.node):
        if n.op_type == "MatMul" and n.input[1] in inits and users[n.input[1]] == 1:
            t = inits.pop(n.input[1])
            w = numpy_helper.to_array(t).astype(np.float32)
            if w.ndim != 2 or w.size < 4096:
                inits[t.name] = t
                continue
            sc = np.abs(w).max(axis=0) / 127.0
            sc[sc == 0] = 1.0
            q = np.clip(np.round(w / sc), -127, 127).astype(np.int8)
            b = t.name
            g.initializer.remove(t)
            g.initializer.extend([numpy_helper.from_array(q, b + "_q8"),
                                  numpy_helper.from_array(sc.astype(np.float32), b + "_scale")])
            front.append(helper.make_node("Cast", [b + "_q8"], [b + "_f"], to=F, name=b + "_cast"))
            front.append(helper.make_node("Mul", [b + "_f", b + "_scale"], [b + "_dq"], name=b + "_dq"))
            n.input[1] = b + "_dq"
            done["matmul"] += 1
        elif n.op_type == "Gather" and n.input[0] in inits and users[n.input[0]] == 1:
            t = inits[n.input[0]]
            w = numpy_helper.to_array(t).astype(np.float32)
            if w.ndim != 2 or w.size < 1_000_000:
                continue
            inits.pop(t.name)
            lo, hi = float(min(w.min(), 0.0)), float(max(w.max(), 0.0))
            sc = (hi - lo) / 255.0
            zp = int(np.clip(round(-lo / sc), 0, 255))
            q = np.clip(np.round(w / sc) + zp, 0, 255).astype(np.uint8)
            b = t.name
            g.initializer.remove(t)
            g.initializer.extend([numpy_helper.from_array(q, b + "_u8"),
                                  numpy_helper.from_array(np.array(sc, np.float32), b + "_scale"),
                                  numpy_helper.from_array(np.array(zp, np.float32), b + "_zp")])
            out = n.output[0]
            n.input[0] = b + "_u8"
            n.output[0] = out + "_u8"
            idx = list(g.node).index(n)
            for k, nd in enumerate([
                    helper.make_node("Cast", [out + "_u8"], [out + "_f"], to=F, name=b + "_rows_cast"),
                    helper.make_node("Sub", [out + "_f", b + "_zp"], [out + "_c"], name=b + "_rows_sub"),
                    helper.make_node("Mul", [out + "_c", b + "_scale"], [out], name=b + "_rows_dq")]):
                g.node.insert(idx + 1 + k, nd)
            done["gather"] += 1
    nodes = front + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"weight-only int8: {done['matmul']} MatMul weights, {done['gather']} embedding table(s)")
    assert done["matmul"] >= 48 and done["gather"] == 1, "expected 12 layers x 4 MatMuls + projection and one token table"


text_int8 = os.path.join(OUT, "mobileclip2-text-int8.onnx")
weight_only_int8(text_fp32, text_int8)
import onnxruntime as ort  # noqa: E402

PROMPTS_TOK = ["cat", "remote", "red car", "a photo of KEYS!", "don't  stop", "Café 42nd st.", "3 dogs & 2 cats",
               "toothbrush", "traffic light", "", "x" * 120]
toks = clip.tokenize(PROMPTS_TOK, truncate=True)
ref_ts = enc(toks).float().numpy()
so = ort.SessionOptions()
s_fp = ort.InferenceSession(text_fp32, so, providers=["CPUExecutionProvider"])
s_q8 = ort.InferenceSession(text_int8, so, providers=["CPUExecutionProvider"])
e_fp = s_fp.run(None, {"tokens": toks.numpy().astype(np.int64)})[0]
e_q8 = s_q8.run(None, {"tokens": toks.numpy().astype(np.int64)})[0]
cos = lambda a, b: float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)))
cos_fp = min(cos(a, b) for a, b in zip(ref_ts, e_fp))
cos_q8 = min(cos(a, b) for a, b in zip(ref_ts, e_q8))
print(f"text onnx fp32 vs torchscript min cos {cos_fp:.6f}; int8 {cos_q8:.4f}")
assert cos_fp > 0.9999, "fp32 ONNX text encoder doesn't match TorchScript"
assert cos_q8 > 0.995, "int8 text encoder too far from fp32"
from collections import Counter  # noqa: E402

_m = onnx.load(text_int8)
_by = Counter()
for _t in _m.graph.initializer:
    _by[onnx.helper.tensor_dtype_to_np_dtype(_t.data_type).name] += len(_t.raw_data) or 0
_consts = sum(len(n.attribute[0].t.raw_data) for n in _m.graph.node if n.op_type == "Constant" and n.attribute and n.attribute[0].t.raw_data)
print("int8 text encoder initializers by type (MB):", {k: round(v / 1e6, 1) for k, v in _by.items()},
      f"constants {_consts / 1e6:.1f} MB")
print(f"text encoder file {os.path.getsize(text_int8) / 1e6:.1f} MB")
assert os.path.getsize(text_int8) < 90e6, "text encoder weights weren't quantized"
os.remove(text_fp32)

# ---------------------------------------------------------------- test image (COCO val2017 #39769: two cats, two remotes)
img_path = os.path.join(OUT, "coco-cats.jpg")
urllib.request.urlretrieve("http://images.cocodataset.org/val2017/000000039769.jpg", img_path)
from PIL import Image  # noqa: E402

rgb = np.array(Image.open(img_path).convert("RGB"))
ih, iw = rgb.shape[:2]
with open(os.path.join(OUT, "coco-cats.rgb"), "wb") as f:     # raw pixels so Java sees identical input
    f.write(struct.pack(">ii", iw, ih))
    f.write(rgb.tobytes())
GT = {"cat": [[13.24, 52.05, 314.02, 470.93], [345.4, 23.85, 640.37, 368.72]],
      "remote": [[40.16, 70.81, 175.55, 117.98], [333.24, 72.55, 368.33, 187.66]]}
x, s, px, py = letterbox(rgb)

# ---------------------------------------------------------------- detectors
names = ["cat", "remote"]
ref = {"H": H, "W": W, "MAXC": MAXC, "conf": CONF, "nmsIou": NMS_IOU,
       "tokenizer": [{"text": t, "ids": [int(v) for v in row if v != 0]} for t, row in zip(PROMPTS_TOK, toks.numpy())],
       "embedFp32": {n: e.tolist() for n, e in zip(PROMPTS_TOK[:2], ref_ts[:2])},
       "image": {"w": iw, "h": ih, "scale": s, "padx": px, "pady": py},
       "gt": GT, "models": {}}
txt_raw = np.zeros((1, MAXC, 512), np.float32)
txt_raw[0, :2] = s_q8.run(None, {"tokens": clip.tokenize(names).numpy().astype(np.int64)})[0]
print("onnx text input:", s_q8.get_inputs()[0].type)


class Wrap(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, images, txt):
        return self.net.predict(images, tpe=txt)


for scale in ("n", "s"):
    print(f"== yoloe-26{scale}")
    m = YOLOE(f"yoloe-26{scale}.yaml").load(f"yoloe-26{scale}-seg.pt")
    net = m.model.eval().float()
    for mod in net.modules():
        if isinstance(mod, Detect):
            mod.end2end = True     # keep the NMS-free one-to-one head; fuse() drops the other one
    net.fuse(verbose=False)
    for mod in net.modules():
        if isinstance(mod, Detect):
            mod.export, mod.format, mod.dynamic, mod.shape = True, "onnx", False, None
            mod.postprocess = lambda p: p          # keep every anchor: [B, A, 4+N]
    w = Wrap(net).eval()
    ti = torch.from_numpy(x)[None]
    tt = torch.from_numpy(txt_raw)
    y_pt = w(ti, tt)
    y_pt = (y_pt[0] if isinstance(y_pt, (list, tuple)) else y_pt).numpy()
    path = os.path.join(OUT, f"yoloe-26{scale}-det.onnx")
    torch.onnx.export(w, (ti, tt), path, input_names=["images", "txt"], output_names=["out"],
                      opset_version=17, dynamo=False)
    try:
        import onnxslim
        onnxslim.slim(path, path)
    except Exception as e:  # optional
        print("onnxslim skipped:", e)
    sd = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    y_ox = sd.run(None, {"images": x[None], "txt": txt_raw})[0]
    dbox = float(np.abs(y_ox[..., :4] - y_pt[..., :4]).max())
    dsc = float(np.abs(y_ox[..., 4:] - y_pt[..., 4:]).max())
    print("output", y_ox.shape, f"max |onnx - torch|: boxes {dbox:.4f} px, scores {dsc:.6f}")
    assert y_ox.ndim == 3 and y_ox.shape[2] == 4 + MAXC and y_ox.shape[1] > 100, "expected [1, anchors, 4+16]"
    assert dbox < 0.5 and dsc < 2e-3
    dets = postprocess(y_ox[0], len(names), s, px, py, iw, ih)
    for d in dets:
        d["label"] = names[d["cls"]]
    print(json.dumps([(d["label"], round(d["score"], 3), [round(v) for v in d["box"]]) for d in dets]))
    for lab, boxes in GT.items():
        found = 0
        for g in boxes:
            best = max((iou(g, d["box"]) for d in dets if d["label"] == lab), default=0)
            print(f"  GT {lab} {g}: best IoU {best:.2f}")
            found += best > 0.6
        # both (large) cats must be found; the small vertical remote is a known miss for nano
        assert found >= (len(boxes) if lab == "cat" else 1), f"yoloe-26{scale} missed {lab}s"
    # Ultralytics' own predictor on the same prompts, as a semantic cross-check.
    m2 = YOLOE(f"yoloe-26{scale}-seg.pt")
    m2.set_classes(names, m2.get_text_pe(names))
    r = m2.predict(img_path, conf=CONF, verbose=False)[0]
    ul = [{"label": names[int(c)], "box": b.tolist()} for b, c in zip(r.boxes.xyxy, r.boxes.cls)]
    for d in ul:
        best = max((iou(d["box"], e["box"]) for e in dets if e["label"] == d["label"]), default=0)
        print(f"  ultralytics {d['label']} {[round(v) for v in d['box']]}: best IoU with ours {best:.2f}")
    ref["models"][f"yoloe-26{scale}-det.onnx"] = {"prompts": names, "dets": dets,
                                                   "rawFirstRows": y_ox[0, :3].tolist()}

with open(os.path.join(OUT, "live-reference.json"), "w") as f:
    json.dump(ref, f)
for fn in sorted(os.listdir(OUT)):
    print(f"{fn:36s} {os.path.getsize(os.path.join(OUT, fn)) / 1e6:8.1f} MB")
