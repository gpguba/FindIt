"""Reference data for FlorenceTest: Hugging Face `tokenizers` ids for the prompts the
app sends, and a synthetic sign image for the OCR test (raw: w, h big-endian, RGB)."""
import json
import struct
import sys

from PIL import Image, ImageDraw, ImageFont
from tokenizers import Tokenizer

out = sys.argv[1]
tok = Tokenizer.from_file(f"{out}/florence/tokenizer.json")
prompts = [
    "Locate the phrases in the caption: cat, remote",
    "Locate the phrases in the caption: keys, wallet, red mug",
    "Locate the objects with category name in the image.",
    "What is the text in the image, with regions?",
    "Locate the blue car on the left in the image.",
    "Locate the phrases in the caption: café crème, naïve 42nd St.",
]
ref = [{"text": p, "ids": tok.encode(p).ids} for p in prompts]
json.dump(ref, open(f"{out}/florence-reference.json", "w"))
print(json.dumps(ref[0]))

img = Image.new("RGB", (800, 400), (245, 245, 240))
d = ImageDraw.Draw(img)
try:
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 96)
except OSError:
    font = ImageFont.load_default(size=96)
d.rectangle([60, 90, 740, 310], outline=(20, 60, 160), width=8)
d.text((110, 140), "FIND IT", fill=(20, 20, 20), font=font)
with open(f"{out}/text-sign.rgb", "wb") as f:
    f.write(struct.pack(">ii", img.width, img.height))
    f.write(img.tobytes())
