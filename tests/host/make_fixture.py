"""Write a tiny GGUF with the keys ModelLoader checks and a few tensors of
different types/sizes, plus a sidecar of expected bytes, to test the mmap loader."""
import sys, numpy as np, gguf
from gguf import quants
out = sys.argv[1]
w = gguf.GGUFWriter(out, "locateanything")
w.add_uint32("locateanything.vit.hidden_size", 1152)
w.add_uint32("locateanything.vit.n_layers", 27)
w.add_uint32("locateanything.lm.n_layers", 36)
w.add_float32("locateanything.lm.rope_theta", 1.0e6)
rng = np.random.default_rng(7)
a = rng.standard_normal((5, 7)).astype(np.float32)          # odd shape -> alignment padding
b = rng.standard_normal((64, 32)).astype(np.float32)
qb = quants.quantize(b, gguf.GGMLQuantizationType.Q8_0)     # raw q8_0 blocks
c = rng.standard_normal((3, 256)).astype(np.float16)
w.add_tensor("vit.pos_emb.weight", a)
w.add_tensor("lm.layer0.q.weight", qb, raw_shape=qb.shape, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
w.add_tensor("lm.tok_embd.weight", c)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
with open(out + ".expect", "wb") as f:
    for name, arr in (("vit.pos_emb.weight", a), ("lm.layer0.q.weight", qb), ("lm.tok_embd.weight", c)):
        raw = arr.tobytes()
        f.write(name.encode() + b"\n" + str(len(raw)).encode() + b"\n" + raw)
print("ok", out)
