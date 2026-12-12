# RASID ONE · DD week-1 v4: real box pixels preserved. The edit model only repaints the set around the box;
# the original box/product pixels are composited back on top (exact colours, exact logo).
import os, time, subprocess, numpy as np, torch
from PIL import Image, ImageOps, ImageFilter

LOG = "/workspace/job/log.txt"
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")

def push(path, url):
    if not url: return "no-url"
    r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-X", "PUT",
                        "-H", "Content-Type: image/jpeg", "--data-binary", "@" + path, url], capture_output=True, text=True)
    return r.stdout.strip()

KEEP = ("Keep the pink box exactly where it is, same size, same position, same perspective, and keep everything inside it "
        "exactly as in the photo. Change only the surroundings: ")
VELVET = ("replace the table and the whole background with a table draped in deep dark teal velvet with soft folds and a dark teal "
          "velvet backdrop; soft studio window light from the top left, a long soft shadow to the right of the box, a few pale pink "
          "rose petals on the velvet. Professional editorial patisserie photograph, clean, nothing else added, no text.")

JOBS = [
  ("in_d9a11971.jpg", "OUT_1", "OUT_1M", KEEP + VELVET),
  ("in_a46450a7.jpg", "OUT_3", "OUT_3M", KEEP + VELVET),
]

from rembg import remove, new_session
sess = new_session("birefnet-general")
log("rembg ready")

from diffusers import QwenImageEditPlusPipeline
pipe = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16).to("cuda")
log("pipe ready")
gen = torch.Generator("cuda").manual_seed(11)

for src, key, mkey, prompt in JOBS:
    try:
        t = time.time()
        img = ImageOps.exif_transpose(Image.open(src).convert("RGB"))
        img.thumbnail((1280, 1280))
        W, H = img.size
        W16, H16 = (W // 16) * 16, (H // 16) * 16
        img = img.resize((W16, H16), Image.LANCZOS); W, H = img.size
        # 1) exact cutout of box + product
        rgba = remove(img, session=sess)
        alpha = rgba.split()[-1].filter(ImageFilter.GaussianBlur(1.5))
        a = np.asarray(alpha).astype(np.float32) / 255.0
        log(key, "mask coverage", f"{a.mean():.2f}")
        # 2) repaint the set around the box
        out = pipe(image=[img], prompt=prompt, negative_prompt=" ", num_inference_steps=40, true_cfg_scale=4.0,
                   width=W, height=H, generator=gen).images[0].resize((W, H), Image.LANCZOS)
        # 3) composite the ORIGINAL pixels back under the mask
        o = np.asarray(out).astype(np.float32); s = np.asarray(img).astype(np.float32)
        comp = o * (1 - a[..., None]) + s * a[..., None]
        final = Image.fromarray(comp.clip(0, 255).astype(np.uint8))
        # 4) crop 4:5 around the box, resize to 1080x1350
        ys, xs = np.where(a > 0.5)
        cy = int(ys.mean()) if len(ys) else H // 2
        th = min(H, int(W * 1.25)); tw = int(th / 1.25)
        y0 = max(0, min(H - th, cy - th // 2)); x0 = max(0, (W - tw) // 2)
        final = final.crop((x0, y0, x0 + tw, y0 + th)).resize((1080, 1350), Image.LANCZOS)
        fn = key.lower() + ".jpg"; final.save(fn, quality=94)
        # mask preview for review
        prev = Image.fromarray((a * 255).astype(np.uint8)).convert("RGB").resize((540, int(540 * H / W)))
        mfn = key.lower() + "_mask.jpg"; prev.save(mfn, quality=80)
        # colour check: box pixels are identical by construction; log mean RGB of masked area
        m = a > 0.8
        log(key, "box mean RGB src", s[m].mean(0).round(1).tolist(), "final-before-crop", comp[m].mean(0).round(1).tolist())
        log(key, src, "ok", f"{time.time()-t:.0f}s", "upload", push(fn, os.environ.get(key, "")), push(mfn, os.environ.get(mkey, "")))
    except Exception as e:
        log(key, src, "FAILED", repr(e)[:500])
log("all done")
