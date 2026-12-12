# RASID ONE · Double Dose cutout library. For each source photo: detect the product box with Grounding DINO,
# segment it with SAM (box prompt), refine the edge, and save a full-resolution RGBA PNG (exact pixels, no repaint).
import os, time, subprocess, numpy as np, torch
from PIL import Image, ImageOps, ImageFilter
from scipy import ndimage
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SamModel, SamProcessor

LOG = "/workspace/job/log.txt"
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")

def push(path, url, ctype):
    if not url: return "no-url"
    r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-X", "PUT", "-H", "Content-Type: " + ctype,
                        "--data-binary", "@" + path, url], capture_output=True, text=True)
    return r.stdout.strip()

# (source file, env key for PNG, detection prompt)
JOBS = [
  ("in_9cb313a5.jpg", "OUT_C1", "pink box of sweets ."),
  ("in_dcc5ba97.jpg", "OUT_C2", "pink box of sweets ."),
  ("in_6c4136d5.jpg", "OUT_C3", "black gift box ."),
  ("in_4c074093.jpg", "OUT_C4", "pink box of sweets ."),
  ("in_2c83da21.jpg", "OUT_C5", "pink box of sweets ."),
  ("in_e21eae8b.jpg", "OUT_C6", "pink box of sweets ."),
  ("in_d75a475a.jpg", "OUT_C7", "pink box of sweets ."),
  ("in_a5fc6c9a.jpg", "OUT_C8", "pink box of sweets ."),
  ("in_6ab23657.jpg", "OUT_C9", "pink box of sweets ."),
]

dev = "cuda"
dproc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
dmodel = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base").to(dev)
sproc = SamProcessor.from_pretrained("facebook/sam-vit-huge")
smodel = SamModel.from_pretrained("facebook/sam-vit-huge").to(dev)
log("models ready")

previews = []
for src, key, prompt in JOBS:
    try:
        t = time.time()
        full = ImageOps.exif_transpose(Image.open(src).convert("RGB"))
        FW, FH = full.size
        work = full.copy(); work.thumbnail((2048, 2048)); W, H = work.size
        # 1) detect
        inp = dproc(images=work, text=prompt, return_tensors="pt").to(dev)
        with torch.no_grad(): out = dmodel(**inp)
        res = dproc.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.3, text_threshold=0.25, target_sizes=[(H, W)])[0]
        if len(res["boxes"]) == 0:
            log(key, "no detection"); continue
        # take the largest box (the product, not a cup)
        boxes = res["boxes"].cpu().numpy(); areas = (boxes[:, 2]-boxes[:, 0])*(boxes[:, 3]-boxes[:, 1])
        b = boxes[int(areas.argmax())].tolist()
        # pad the box a little so the open lid is not clipped
        px, py = (b[2]-b[0])*0.03, (b[3]-b[1])*0.03
        b = [max(0, b[0]-px), max(0, b[1]-py), min(W, b[2]+px), min(H, b[3]+py)]
        # 2) segment with SAM, box prompt
        sin = sproc(work, input_boxes=[[b]], return_tensors="pt").to(dev)
        with torch.no_grad(): sout = smodel(**sin, multimask_output=True)
        masks = sproc.image_processor.post_process_masks(sout.pred_masks.cpu(), sin["original_sizes"].cpu(), sin["reshaped_input_sizes"].cpu())[0][0]
        scores = sout.iou_scores.cpu()[0][0]
        # pick the candidate that covers the most of the detection box (whole box, not just the lid), then fill interior holes
        cands = [mm.numpy() for mm in masks]
        bx0, by0, bx1, by1 = [int(v) for v in b]
        areas = [c[by0:by1, bx0:bx1].mean() for c in cands]
        m = cands[int(np.argmax(areas))]
        m = ndimage.binary_fill_holes(m)
        # keep only the largest connected component
        lab, n = ndimage.label(m)
        if n > 1:
            sizes = ndimage.sum(m, lab, range(1, n + 1)); m = lab == (int(np.argmax(sizes)) + 1)
        m = m.astype(np.uint8) * 255
        # 3) refine edge: small close + feather, upscale to full res
        mimg = Image.fromarray(m).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5)).filter(ImageFilter.GaussianBlur(1.2))
        mfull = mimg.resize((FW, FH), Image.LANCZOS)
        a = np.asarray(mfull)
        ys, xs = np.where(a > 20)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        rgba = full.convert("RGBA"); rgba.putalpha(mfull)
        cut = rgba.crop((x0, y0, x1 + 1, y1 + 1))
        fn = key.lower() + ".png"; cut.save(fn, optimize=False)
        cov = (a > 128).mean()
        log(key, src, f"det={float(res['scores'].max()):.2f} boxcov={max(areas):.2f} cov={cov:.2f} size={cut.size} {time.time()-t:.0f}s upload", push(fn, os.environ.get(key, ""), "image/png"))
        pv = cut.copy(); pv.thumbnail((500, 500))
        bg = Image.new("RGBA", pv.size, (40, 90, 88, 255)); bg.alpha_composite(pv); previews.append(bg.convert("RGB"))
    except Exception as e:
        log(key, src, "FAILED", repr(e)[:400])

if previews:
    w = sum(p.width for p in previews) + 10 * (len(previews) + 1); h = max(p.height for p in previews) + 20
    sheet = Image.new("RGB", (w, h), (20, 20, 20)); x = 10
    for p in previews: sheet.paste(p, (x, 10)); x += p.width + 10
    sheet.save("preview.jpg", quality=80)
    log("preview upload", push("preview.jpg", os.environ.get("OUT_PREVIEW", ""), "image/jpeg"))
log("all done")
