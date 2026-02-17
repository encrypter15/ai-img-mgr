import os
import sqlite3
import argparse
import datetime
from pathlib import Path
from typing import Optional

try:
    import torch
    from diffusers import StableDiffusionPipeline
    from PIL import Image
except ImportError:
    print("Missing dependencies. Run: pip install -r requirements.txt")
    exit(1)

# CONFIG
BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "images"
DB_PATH = BASE_DIR / "images.db"
MODEL_ID = "runwayml/stable-diffusion-v1-5"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

IMAGES_DIR.mkdir(exist_ok=True)

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute('''
        CREATE TABLE IF NOT EXISTS images (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            filename        TEXT NOT NULL UNIQUE,
            is_generated    INTEGER NOT NULL DEFAULT 0,
            original_id     INTEGER,
            prompt          TEXT,
            negative_prompt TEXT,
            seed            INTEGER,
            guidance_scale  REAL DEFAULT 7.5,
            steps           INTEGER DEFAULT 50,
            created_at      TEXT NOT NULL,
            ingested_at     TEXT,
            FOREIGN KEY (original_id) REFERENCES images(id)
        )
        ''')

def register_image(filename, is_generated=False, original_id=None, prompt=None, 
                   negative_prompt=None, seed=None, guidance=7.5, steps=50):
    now = datetime.datetime.now().isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute('''
            INSERT OR IGNORE INTO images (
                filename, is_generated, original_id, prompt, negative_prompt,
                seed, guidance_scale, steps, created_at, ingested_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?)
        ''', (filename, int(is_generated), original_id, prompt, negative_prompt,
              seed, guidance, steps, now, now if not is_generated else None))
        return cur.lastrowid

def list_images(show_all=False):
    where = "" if show_all else "WHERE is_generated = 0"
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(f"SELECT id, filename, is_generated, prompt, created_at FROM images {where} ORDER BY created_at DESC").fetchall()

    if not rows:
        print("Library is empty.")
        return

    print(f"{'ID':>5}  {'Filename':<40}  Gen?  {'Prompt':<40}  Date")
    print("─" * 110)
    for r in rows:
        pshort = (r[3] or "—")[:37] + ('...' if r[3] and len(r[3]) > 37 else '')
        print(f"{r[0]:>5}  {r[1]:<40}  {'Y' if r[2] else ' ':^3}  {pshort:<40}  {r[4][:16]}")

def ingest(source_dir):
    src = Path(source_dir).expanduser().resolve()
    if not src.is_dir():
        print(f"Error: {src} is not a directory.")
        return
    
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    count = 0
    for file in src.iterdir():
        if file.suffix.lower() in exts:
            target = IMAGES_DIR / file.name
            if not target.exists():
                target.write_bytes(file.read_bytes())
                register_image(file.name)
                count += 1
    print(f"Ingested {count} images.")

def generate(prompt, negative="", seed=None, steps=50, guidance=7.5, width=512, height=512):
    print(f"Loading {MODEL_ID} on {DEVICE}...")
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=DTYPE, safety_checker=None).to(DEVICE)
    
    gen = torch.Generator(device=DEVICE).manual_seed(seed) if seed is not None else None
    
    print("Generating...")
    image = pipe(prompt=prompt, negative_prompt=negative, num_inference_steps=steps, 
                 guidance_scale=guidance, width=width, height=height, generator=gen).images[0]

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"gen_{ts}.png"
    image.save(IMAGES_DIR / fname)
    
    register_image(fname, True, prompt=prompt, negative_prompt=negative, seed=seed, guidance=guidance, steps=steps)
    print(f"Saved to {fname}")

def main():
    init_db()
    parser = argparse.ArgumentParser()
    sp = parser.add_subparsers(dest="cmd", required=True)

    i = sp.add_parser("ingest")
    i.add_argument("folder")

    g = sp.add_parser("generate")
    g.add_argument("--prompt", required=True)
    g.add_argument("--negative", default="")
    g.add_argument("--seed", type=int)
    g.add_argument("--steps", type=int, default=50)
    g.add_argument("--guidance", type=float, default=7.5)
    g.add_argument("--width", type=int, default=512)
    g.add_argument("--height", type=int, default=512)

    l = sp.add_parser("list")
    l.add_argument("--all", action="store_true")

    args = parser.parse_args()
    if args.cmd == "ingest":
        ingest(args.folder)
    elif args.cmd == "list":
        list_images(args.all)
    elif args.cmd == "generate":
        # Filter out 'cmd' so it doesn't break the generate function signature
        params = {k: v for k, v in vars(args).items() if k != 'cmd'}
        generate(**params)

if __name__ == "__main__":
    main()
