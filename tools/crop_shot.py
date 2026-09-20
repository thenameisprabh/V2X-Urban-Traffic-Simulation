"""Crop and upscale a region of a screenshot, for judging render detail."""
import sys
from PIL import Image
src, dst = sys.argv[1], sys.argv[2]
x, y, w, h = (int(a) for a in sys.argv[3:7])
z = float(sys.argv[7]) if len(sys.argv) > 7 else 3.0
im = Image.open(src).crop((x, y, x + w, y + h))
im = im.resize((int(w * z), int(h * z)), Image.NEAREST)
im.save(dst)
print(dst, im.size)
