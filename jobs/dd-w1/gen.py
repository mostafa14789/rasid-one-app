# RASID ONE · Double Dose week-1 · editorial restyle of real kitchen photos.
# Model: Qwen-Image-Edit-2511 (Apache-2.0). Keeps the pink box + logo + sweets, changes set, light and composition.
import os, sys, time, subprocess, torch
from PIL import Image, ImageOps

LOG = "/workspace/job/log.txt"
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")

def push(path, url):
    if not url: return "no-url"
    r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-X", "PUT",
                        "-H", "Content-Type: image/jpeg", "--data-binary", "@" + path, url],
                       capture_output=True, text=True)
    return r.stdout.strip()

def pushlog():
    u = os.environ.get("OUT_LOG")
    if u:
        subprocess.run(["curl", "-s", "-o", "/dev/null", "-X", "PUT", "-H", "Content-Type: application/octet-stream",
                        "--data-binary", "@" + LOG, u])

KEEP = ("Keep the pink Double Dose box, its printed logo and text on the lid, and the sweets exactly as they are in the photo: "
        "same box shape, same colour, same logo, same product. Do not add any text or new logos. ")
VELVET = ("Professional editorial food photograph, portrait 4:5. The box sits on a table draped in deep dark teal velvet "
          "with soft folds, in front of a dark teal velvet backdrop. Soft studio window light from the top left, long soft "
          "shadow to the right, a few pale pink rose petals scattered on the velvet. Moody, luxurious, high-end patisserie look, "
          "shallow depth of field, clean and uncluttered.")
PINK = ("Professional editorial food photograph, portrait 4:5. Dusty terracotta pink plaster wall as backdrop and a matching "
        "dusty pink floor, warm soft daylight from the top left with long soft shadows. Minimal, clean, high-end patisserie look, "
        "shallow depth of field, nothing else in frame.")

JOBS = [
  ("in_d9a11971.jpg", "OUT_1", KEEP + VELVET + " The open box is placed slightly to the back; in front of it a neat small pyramid of three brownie squares on the velvet."),
  ("in_1febd11e.jpg", "OUT_2", KEEP + PINK + " Show one brownie square cut open standing upright in front, with a diagonal row of brownie squares receding behind it across the pink floor; the box is out of frame."),
  ("in_a46450a7.jpg", "OUT_3", KEEP + VELVET + " The open box of Tiger Bite squares on the velvet, one square standing on top showing its layers, petals around."),
  ("in_cb4b96e3.jpg", "OUT_4", KEEP + PINK + " The open box with the chocolate dipped pieces on the pink floor, a small puddle of melted chocolate and a spoon next to it."),
  ("in_9e4bbfd0.jpg", "OUT_5", KEEP + VELVET + " A large Friday gathering scene: the open box on the velvet with a small Arabic coffee cup and a small serving plate of five mixed pieces beside it."),
  ("in_39739e39.jpg", "OUT_6", KEEP + PINK + " The open box on the pink floor seen from a low 3/4 angle, two brownie squares in front of it, crumbs on the floor."),
]

def load():
    from diffusers import QwenImageEditPlusPipeline
    for name in ("Qwen/Qwen-Image-Edit-2511", "Qwen/Qwen-Image-Edit-2509"):
        try:
            log("loading", name)
            p = QwenImageEditPlusPipeline.from_pretrained(name, torch_dtype=torch.bfloat16)
            log("downloaded", name); pushlog()
            p.to("cuda")
            log("loaded", name)
            return p
        except Exception as e:
            log("load failed", name, repr(e)[:300])
    raise SystemExit("no model")

log("torch", torch.__version__, "cuda", torch.cuda.is_available())
pushlog()
pipe = load()
pushlog()
gen = torch.Generator("cuda").manual_seed(7)
for src, key, prompt in JOBS:
    try:
        img = ImageOps.exif_transpose(Image.open(src).convert("RGB"))
        img.thumbnail((1280, 1280))
        t = time.time()
        out = pipe(image=[img], prompt=prompt, negative_prompt=" ", num_inference_steps=40,
                   true_cfg_scale=4.0, width=1024, height=1280, generator=gen).images[0]
        out = out.resize((1080, 1350), Image.LANCZOS)
        fn = key.lower() + ".jpg"
        out.save(fn, quality=94)
        code = push(fn, os.environ.get(key, ""))
        log(key, src, "ok", f"{time.time()-t:.0f}s", "upload", code)
    except Exception as e:
        log(key, src, "FAILED", repr(e)[:400])
    pushlog()
log("all done")
