"""Paint an exported room with an image model that runs on this computer.

The model is Z-Image-Turbo with its Union 2.1 control add-on, both under the
Apache 2.0 licence. It starts from an underpainting made of brush strokes, lit
by the real light and shadows of colour.png, and follows the room's outlines
and shadow edges. Starting from noise loses the light direction; starting from
flat colour loses the brush strokes.

    uv venv --python 3.11 .venv-paint
    VIRTUAL_ENV=.venv-paint uv pip install torch diffusers==0.43.0 transformers accelerate pillow numpy
    .venv-paint/bin/python tools/painted-room/paint_room.py --passes room-passes

The first run downloads about 40 GB. A 1920x1080 painting then takes 7 to 8
minutes on an M1 Max with 64 GB. Each painting is saved with a JSON file of its
settings, so it can be made again. Check the result with
export_passes.py --overlay.

The jobs file holds a prompt and a list of paintings. Each painting has a name
and optionally:

    seed        random seed (1)
    size        "full" or "half" (full); half is for quick tries
    control     "edges", "edges+shadow", "depth" or "edges+depth" (edges+shadow)
    scale       how strictly to follow the guide (0.8); at 0.6 it invents objects
    start       steps to skip (2): 0 ignores the underpainting, 4 barely repaints it
    steps       total steps (8), which is what the add-on was trained for
    base_image  "brushwork", "brushwork-soft" or "colour" (brushwork)
    prompt      a prompt for this painting only
"""

import argparse
import copy
import gc
import hashlib
import json
import os
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
BASE = ("Tongyi-MAI/Z-Image-Turbo", "f332072aa78be7aecdf3ee76d5c247082da564a6")
CTRL = (
    "alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1",
    "5155fc56d17821007d6f62ac192c09e0f0e72016",
    "Z-Image-Turbo-Fun-Controlnet-Union-2.1-2602-8steps.safetensors",
)
CTRL_CONFIG = {
    "_class_name": "ZImageControlNetModel",
    "_diffusers_version": "0.36.0.dev0",
    "add_control_noise_refiner": "control_noise_refiner",
    "all_f_patch_size": [1],
    "all_patch_size": [2],
    "control_in_dim": 33,
    "control_layers_places": [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28],
    "control_refiner_layers_places": [0, 1],
    "dim": 3840,
    "n_heads": 30,
    "n_kv_heads": 30,
    "n_refiner_layers": 2,
    "norm_eps": 1e-05,
    "qk_norm": True,
}
BACKDROP = (26, 26, 26)


def canvas(passes, size):
    """Output size, padded size and the padding that keeps pixels aligned."""
    w, h = Image.open(f"{passes}/colour.png").size
    if size == "half":
        w, h = w // 2, h // 2
    pw, ph = -(-w // 16) * 16, -(-h // 16) * 16
    return (w, h), (pw, ph), ((pw - w) // 2, (ph - h) // 2)


def pad(img, padded, offset):
    a = np.asarray(img)
    ox, oy = offset
    px = (ox, padded[0] - a.shape[1] - ox)
    py = (oy, padded[1] - a.shape[0] - oy)
    return Image.fromarray(np.pad(a, (py, px, (0, 0)), mode="edge"))


def guide(passes, kind, size):
    out, padded, off = canvas(passes, size)
    lines = Image.open(f"{passes}/edges.png").convert("RGBA").getchannel("A")
    if out != lines.size:  # keep one-pixel lines when shrinking
        lines = (
            lines.filter(ImageFilter.MaxFilter(3))
            .resize(out, Image.BOX)
            .point(lambda v: 255 if v > 90 else 0)
        )
    lines = np.asarray(lines, dtype=np.float32) / 255
    d = np.asarray(Image.open(f"{passes}/depth.png")).astype(np.float32)
    hit = d > 0
    near, far = d[hit].min(), d[hit].max()
    depth = np.where(
        hit, 0.15 + 0.85 * (far - d) / (far - near), 0.0
    )  # near is bright, none is black
    depth = (
        np.asarray(
            Image.fromarray((depth * 255).astype(np.uint8)).resize(out, Image.BOX), dtype=np.float32
        )
        / 255
    )
    sun = (
        np.asarray(
            Image.open(f"{passes}/shadow.png")
            .convert("L")
            .filter(ImageFilter.MedianFilter(5))
            .resize(out, Image.BOX)
        )
        > 127
    )
    hit = depth > 0
    rim = np.zeros(sun.shape, bool)
    rim[:, 1:] |= (sun[:, 1:] != sun[:, :-1]) & hit[:, 1:] & hit[:, :-1]
    rim[1:] |= (sun[1:] != sun[:-1]) & hit[1:] & hit[:-1]
    a = {
        "edges": lines,
        "edges+shadow": np.maximum(lines, rim * 1.0),
        "depth": depth,
        "edges+depth": np.maximum(depth * 0.8, lines),
    }[kind]
    return pad(Image.fromarray((a * 255).astype(np.uint8)).convert("RGB"), padded, off)


# Stroke palettes by the start of the object's name: colours in light, colours
# in shadow, stroke angles in degrees. The last one, wood, fits any name.
STROKES = {
    "Floor": (
        ["#c8582c", "#b8452a", "#d9793a", "#8d4a6e", "#a65a4a", "#e09a58", "#6f4a86", "#c86a3c"],
        ["#3a2358", "#2c1d4e", "#4a2a5e", "#1f2050"],
        (27, -27),
    ),
    "WallWest": (
        ["#3f9a94", "#2f7f86", "#7fae8c", "#c2b25a", "#4f8fa0", "#a8b878", "#2c6a7c", "#d8c67c"],
        ["#1c3560", "#232a5c", "#17405e"],
        (90, 80, 100),
    ),
    "Wall": (
        ["#2f7c84", "#25667a", "#4f9490", "#8f9c58", "#356f96", "#b09a4c", "#1f5670", "#5d86a0"],
        ["#182c56", "#1f2450", "#143a56"],
        (90, 80, 100),
    ),
    "Pillar": (
        ["#b9c8d0", "#d8dccb", "#94a9bf", "#c6b7a4", "#8d9cb8"],
        ["#4a5080", "#3a3f70", "#5a5a88"],
        (90, 86, 94),
    ),
    "": (
        ["#d68a2e", "#c06a26", "#e8ac4c", "#a8542a", "#cf9a56"],
        ["#4a2440", "#3a1f48", "#5a2c3c"],
        (27, -27, 90),
    ),
}


def rgb(code):
    return np.array([int(code[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)


def brushwork(passes, size, seed=7, soft=False):
    """An underpainting built from brush strokes, lit by the colour render's own light and shadows."""
    out, padded, off = canvas(passes, size)
    rng = np.random.default_rng(seed)
    c = np.asarray(Image.open(f"{passes}/colour.png").convert("RGBA")).astype(np.float32) / 255
    ids = np.asarray(Image.open(f"{passes}/ids.png").convert("RGB"))
    in_sun = np.asarray(Image.open(f"{passes}/shadow.png").convert("L")) > 127
    lum = c[..., :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    room_lit = np.percentile(lum[in_sun], 95) if in_sun.any() else 0.0
    img = np.full(ids.shape, (15, 17, 32), dtype=np.float32)
    for code, name in json.load(open(f"{passes}/scene.json"))["ids"]["objects"].items():
        m = (ids == rgb(code)).all(-1)
        if not m.any():
            continue
        lit, dark, angles = next(v for k, v in STROKES.items() if name.startswith(k))
        ys, xs = np.nonzero(m)
        area = len(ys)
        big = min(1.0, (area / 150000) ** 0.5)
        # soft: wider wall strokes in closer colours, so the wall reads as one surface and not as a mural
        calm = 0.45 if soft and name.startswith("Wall") else 0.0
        layers = []
        for palette in (lit, dark):
            layer = Image.new("RGB", (ids.shape[1], ids.shape[0]), palette[0])
            draw = ImageDraw.Draw(layer)
            mean = np.mean([rgb(h) for h in palette], axis=0)
            for _ in range(int(area / (260 + 900 * big)) + 40):
                i = rng.integers(area)
                a = np.deg2rad(rng.choice(angles) + rng.normal(0, 9))
                length, width = (
                    rng.uniform(30, 150) * (0.25 + 0.75 * big),
                    rng.uniform(5, 24) * (0.35 + 0.65 * big),
                )
                dx, dy = np.cos(a) * length / 2, np.sin(a) * length / 2
                col = tuple(
                    int(v)
                    for v in np.clip(
                        rgb(rng.choice(palette)) * (1 - calm) + mean * calm + rng.normal(0, 9, 3),
                        0,
                        255,
                    )
                )
                draw.line(
                    (xs[i] - dx, ys[i] - dy, xs[i] + dx, ys[i] + dy),
                    fill=col,
                    width=max(2, int(width * (1 + 1.6 * calm))),
                )
            layer = layer.filter(ImageFilter.GaussianBlur(3)) if soft and big > 0.5 else layer
            layers.append(np.asarray(layer, dtype=np.float32)[m])
        # An object is lit where it is about as bright as its own brightest parts. One that the
        # sun hardly reaches has no lit parts to compare with, so compare it with the room's.
        lit_level = np.percentile(lum[m], 95)
        if in_sun[m].mean() < 0.05:
            lit_level = max(lit_level, room_lit)
        t = np.clip((lum[m] / lit_level - 0.42) / 0.5, 0, 1)[:, None]
        img[m] = layers[1] + (layers[0] - layers[1]) * t
    flat = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    return pad(flat.resize(out, Image.LANCZOS), padded, off)


def colour(passes, size):
    out, padded, off = canvas(passes, size)
    c = Image.open(f"{passes}/colour.png").convert("RGBA")
    flat = Image.alpha_composite(Image.new("RGBA", c.size, BACKDROP + (255,)), c).convert("RGB")
    return pad(flat.resize(out, Image.LANCZOS), padded, off)


def free_memory(torch):
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def paint(passes, jobs_path, out_dir):
    import torch
    from diffusers import (
        ZImageControlNetModel,
        ZImageControlNetPipeline,
        ZImagePipeline,
        ZImageTransformer2DModel,
    )
    from diffusers.pipelines.z_image import pipeline_z_image_controlnet as zc
    from huggingface_hub import hf_hub_download, snapshot_download

    with open(jobs_path) as f:
        spec = json.load(f)
    device = "mps" if torch.backends.mps.is_available() else "cuda"
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    base = snapshot_download(BASE[0], revision=BASE[1], ignore_patterns=["assets/*"])
    dtype = getattr(torch, spec.get("dtype", "bfloat16"))
    # Encode the prompts first and free the text model: it needs 8 GB of its own.
    embeds, cache = {}, f"{out_dir}/.prompts"
    os.makedirs(cache, exist_ok=True)

    def key(p):
        digest = hashlib.sha256((BASE[1] + str(dtype) + p).encode()).hexdigest()
        return f"{cache}/{digest[:16]}.pt"

    prompts = sorted({j.get("prompt", spec["prompt"]) for j in spec["jobs"]})
    missing = [p for p in prompts if not os.path.exists(key(p))]
    if missing:
        enc = ZImagePipeline.from_pretrained(base, transformer=None, vae=None, torch_dtype=dtype)
        enc.text_encoder.to(device)
        with torch.no_grad():
            for p in missing:
                e = enc.encode_prompt(prompt=p, do_classifier_free_guidance=False, device=device)[0]
                # Under its final name only once complete, so a stopped run leaves nothing broken.
                torch.save([x.cpu() for x in e], key(p) + ".part")
                os.replace(key(p) + ".part", key(p))
        del enc
        free_memory(torch)
    for p in prompts:
        embeds[p] = torch.load(key(p), weights_only=True)
    print(f"prompts ready in {time.time() - t0:.0f} s", flush=True)
    # The add-on ships without a config, so write the library's own for it.
    config_dir = tempfile.mkdtemp()
    with open(f"{config_dir}/config.json", "w") as f:
        json.dump(CTRL_CONFIG, f)
    control = ZImageControlNetModel.from_single_file(
        hf_hub_download(CTRL[0], CTRL[2], revision=CTRL[1]), config=config_dir, torch_dtype=dtype
    ).to(device)
    transformer = ZImageTransformer2DModel.from_pretrained(
        base, subfolder="transformer", torch_dtype=dtype
    ).to(device)
    free_memory(torch)
    pipe = ZImageControlNetPipeline.from_pretrained(
        base,
        controlnet=control,
        transformer=transformer,
        text_encoder=None,
        tokenizer=None,
        torch_dtype=dtype,
    )
    pipe.vae.to(torch.float32)  # full precision keeps colours clean; the guide is cast back below

    def cast(a):
        return a.to(dtype) if torch.is_tensor(a) and a.is_floating_point() and a.dim() == 5 else a

    control.register_forward_pre_hook(lambda _m, args: tuple(cast(a) for a in args))
    pipe.to(device)
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)

    for job in spec["jobs"]:
        prompt, size = job.get("prompt", spec["prompt"]), job.get("size", "full")
        steps, start, seed = job.get("steps", 8), job.get("start", 2), job.get("seed", 1)
        kind, scale = job.get("control", "edges+shadow"), job.get("scale", 0.8)
        base_img = job.get("base_image", "brushwork") if start else None
        out, (pw, ph), (ox, oy) = canvas(passes, size)
        gen = torch.Generator("cpu").manual_seed(seed)
        sigmas = zc.get_default_z_image_sigmas(steps)[start:]
        lat_shape = (1, pipe.transformer.config.in_channels, 2 * (ph // 16), 2 * (pw // 16))
        noise = torch.randn(lat_shape, generator=gen, dtype=torch.float32)
        latents = noise
        if start:
            sched, cfg = copy.deepcopy(pipe.scheduler), pipe.scheduler.config
            mu = zc.calculate_shift(
                lat_shape[2] * lat_shape[3] // 4,
                cfg.get("base_image_seq_len", 256),
                cfg.get("max_image_seq_len", 4096),
                cfg.get("base_shift", 0.5),
                cfg.get("max_shift", 1.15),
            )
            sched.set_timesteps(sigmas=sigmas, mu=mu, device="cpu")
            s = float(sched.sigmas[0])
            if base_img == "colour":
                base_rgb = colour(passes, size)
            else:
                base_rgb = brushwork(passes, size, soft=base_img == "brushwork-soft")
            x = torch.from_numpy(np.asarray(base_rgb, dtype=np.float32) / 127.5 - 1)
            x = x.permute(2, 0, 1)[None].to(device)
            with torch.no_grad():
                x0 = pipe.vae.encode(x).latent_dist.mode().cpu()
            x0 = (x0 - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
            latents = s * noise + (1 - s) * x0
        t = time.time()
        img = pipe(
            prompt_embeds=[e.to(device, dtype) for e in embeds[prompt]],
            control_image=guide(passes, kind, size),
            controlnet_conditioning_scale=scale,
            height=ph,
            width=pw,
            num_inference_steps=len(sigmas),
            sigmas=list(sigmas),
            guidance_scale=0.0,
            latents=latents,
        ).images[0]
        img = img.crop((ox, oy, ox + out[0], oy + out[1]))
        path = f"{out_dir}/{job['name']}.png"
        img.save(path)
        json.dump(
            {
                "model": BASE,
                "control_model": CTRL,
                "dtype": str(dtype),
                "size": out,
                "seed": seed,
                "control": kind,
                "scale": scale,
                "steps": steps,
                "start": start,
                "base_image": base_img,
                "prompt": prompt,
                "seconds": round(time.time() - t),
            },
            open(path[:-4] + ".json", "w"),
            indent=2,
        )
        print(
            f"{job['name']}: {time.time() - t:.0f} s, brightness {np.asarray(img).mean():.0f}",
            flush=True,
        )
        free_memory(torch)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Paint an exported room with a local image model.")
    parser.add_argument(
        "--passes", default="room-passes", help="folder written by export_passes.py"
    )
    parser.add_argument(
        "--jobs", default=f"{here}/demo-room-painting.json", help="prompt and settings"
    )
    parser.add_argument("--out", help="folder for the paintings (default: PASSES/paintings)")
    parser.add_argument(
        "--guides-only", action="store_true", help="write the guide and base images, then stop"
    )
    args = parser.parse_args()
    out = args.out or f"{args.passes}/paintings"
    if args.guides_only:
        os.makedirs(out, exist_ok=True)
        for kind in ("edges", "edges+shadow", "depth", "edges+depth"):
            guide(args.passes, kind, "full").save(f"{out}/guide-{kind}.png")
        brushwork(args.passes, "full").save(f"{out}/base-brushwork.png")
        brushwork(args.passes, "full", soft=True).save(f"{out}/base-brushwork-soft.png")
    else:
        paint(args.passes, args.jobs, out)


if __name__ == "__main__":
    main()
