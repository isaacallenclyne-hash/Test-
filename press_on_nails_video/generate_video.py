#!/usr/bin/env python3
"""TikTok-style animated tutorial video: how to install press-on nails.

Renders 2D motion-graphic frames with Pillow, generates a voiceover with
pico2wave, synthesizes a background beat with numpy, and assembles the
final vertical (1080x1920) MP4 with ffmpeg.
"""

import math
import os
import struct
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
FPS = 30
SR = 44100
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(OUT_DIR, "build")
os.makedirs(TMP, exist_ok=True)

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_font_cache = {}


def font(size):
    size = max(8, int(size))
    if size not in _font_cache:
        _font_cache[size] = ImageFont.truetype(FONT_PATH, size)
    return _font_cache[size]


# ---------------------------------------------------------------- scenes ---
SCENES = [
    dict(key="hook", pill="NAIL TUTORIAL", caption="SALON NAILS\nAT HOME?!",
         voice="Salon nails at home in ten minutes? Here's how to install "
               "press on nails the right way. Save this!",
         grad=((255, 94, 158), (120, 40, 200))),
    dict(key="prep", pill="STEP 1 OF 5", caption="STEP 1\nPREP",
         voice="Step one: prep. Push back your cuticles and buff each nail "
               "until it's matte.",
         grad=((255, 140, 90), (200, 50, 120))),
    dict(key="cleanse", pill="STEP 2 OF 5", caption="STEP 2\nCLEANSE",
         voice="Step two: cleanse. Wipe every nail with rubbing alcohol. "
               "Oily nails are the number one reason press ons pop off.",
         grad=((80, 200, 255), (60, 60, 220))),
    dict(key="size", pill="STEP 3 OF 5", caption="STEP 3\nSIZE",
         voice="Step three: size. Match each press on to your natural nail. "
               "It should fit side wall to side wall.",
         grad=((180, 120, 255), (90, 30, 160))),
    dict(key="glue", pill="STEP 4 OF 5", caption="STEP 4\nGLUE + PRESS",
         voice="Step four: glue. Use a thin layer, press down at a forty "
               "five degree angle, and hold for thirty seconds.",
         grad=((255, 100, 130), (150, 20, 110))),
    dict(key="finish", pill="STEP 5 OF 5", caption="STEP 5\nFINISH",
         voice="Step five: finish. File the edges and seal everything with "
               "a top coat.",
         grad=((255, 180, 80), (230, 60, 130))),
    dict(key="outro", pill="YOU'RE DONE!", caption="FOLLOW\nFOR MORE!",
         voice="Done! These can last up to two weeks. Follow for more nail "
               "hacks.",
         grad=((255, 90, 180), (70, 20, 140))),
]

# ----------------------------------------------------------------- audio ---


def make_voice():
    """TTS each scene, speed it up slightly, return per-scene durations."""
    segs = []
    for i, sc in enumerate(SCENES):
        raw = os.path.join(TMP, f"v{i}_raw.wav")
        out = os.path.join(TMP, f"v{i}.wav")
        subprocess.run(["pico2wave", "-l", "en-US", "-w", raw, sc["voice"]],
                       check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw,
                        "-filter:a", "atempo=1.12",
                        "-ar", str(SR), "-ac", "1", out], check=True)
        with wave.open(out) as f:
            dur = f.getnframes() / f.getframerate()
        segs.append((out, dur))
    return segs


def build_voice_track(segs, pads):
    parts = []
    for (path, dur), pad in zip(segs, pads):
        with wave.open(path) as f:
            data = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
        parts.append(data.astype(np.float32))
        parts.append(np.zeros(int(pad * SR), dtype=np.float32))
    track = np.concatenate(parts)
    path = os.path.join(TMP, "voice.wav")
    write_wav(path, track)
    return path, len(track) / SR


def write_wav(path, samples):
    samples = np.clip(samples, -32767, 32767).astype(np.int16)
    with wave.open(path, "w") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(samples.tobytes())


def make_music(duration):
    """Simple 120 BPM lo-fi beat: kick, hats, snare, bass line."""
    n = int(duration * SR)
    t = np.arange(n) / SR
    out = np.zeros(n, dtype=np.float32)
    beat = 0.5  # 120 bpm

    def add(start, sig):
        i = int(start * SR)
        j = min(n, i + len(sig))
        if i < n:
            out[i:j] += sig[: j - i]

    # percussion one-shots
    kt = np.arange(int(0.18 * SR)) / SR
    kick = np.sin(2 * np.pi * (130 * np.exp(-kt * 14) + 45) * kt) * \
        np.exp(-kt * 18) * 9000
    ht = np.arange(int(0.05 * SR)) / SR
    rng = np.random.default_rng(7)
    hat = rng.standard_normal(len(ht)) * np.exp(-ht * 90) * 1700
    st = np.arange(int(0.12 * SR)) / SR
    snare = (rng.standard_normal(len(st)) * 0.7 +
             np.sin(2 * np.pi * 190 * st)) * np.exp(-st * 30) * 5200

    bass_notes = [55.0, 43.65, 65.41, 49.0]  # A1 F1 C2 G1
    b = 0.0
    k = 0
    while b < duration:
        add(b, kick)
        if k % 2 == 1:
            add(b, snare)
        add(b + beat / 2, hat)
        bar = int(b // (beat * 4)) % 4
        f0 = bass_notes[bar]
        bt = np.arange(int(beat * 0.9 * SR)) / SR
        bass = (np.sin(2 * np.pi * f0 * bt) +
                0.4 * np.sin(2 * np.pi * f0 * 2 * bt)) * \
            np.exp(-bt * 3.0) * 4200
        add(b, bass)
        b += beat
        k += 1
    path = os.path.join(TMP, "music.wav")
    write_wav(path, out)
    return path


# ---------------------------------------------------------------- visual ---


def ease_out_back(x):
    c1, c3 = 1.70158, 2.70158
    x = min(max(x, 0.0), 1.0)
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def make_gradient(c1, c2):
    top = np.array(c1, dtype=np.float32)
    bot = np.array(c2, dtype=np.float32)
    ramp = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    img = (top[None, None, :] * (1 - ramp[:, :, None]) +
           bot[None, None, :] * ramp[:, :, None])
    img = np.repeat(img, W, axis=1).astype(np.uint8)
    return Image.fromarray(img, "RGB")


def capsule(d, p1, p2, r, fill, outline=None, ow=0):
    (x1, y1), (x2, y2) = p1, p2
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy) or 1.0
    ux, uy = dx / L, dy / L
    px, py = -uy * r, ux * r
    poly = [(x1 + px, y1 + py), (x2 + px, y2 + py),
            (x2 - px, y2 - py), (x1 - px, y1 - py)]
    d.polygon(poly, fill=fill)
    d.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=fill)
    d.ellipse([x2 - r, y2 - r, x2 + r, y2 + r], fill=fill)
    if outline:
        d.line([p1, p2], fill=outline, width=ow)


SKIN = (235, 180, 145)
SKIN_DK = (205, 148, 115)
BARE = (245, 215, 205)
POLISH = (255, 45, 130)
POLISH_HI = (255, 150, 200)

# (base, tip, radius) — upright hand, fingers pointing up
FINGERS = [
    ((430, 1280), (405, 985), 46),   # index
    ((540, 1270), (538, 930), 48),   # middle
    ((650, 1280), (668, 995), 46),   # ring
    ((748, 1310), (788, 1095), 38),  # pinky
]
THUMB = ((385, 1400), (288, 1250), 50)


def nail_rect(tip, r, ux, uy, scale=1.0):
    cx = tip[0] + ux * r * 0.35
    cy = tip[1] + uy * r * 0.35
    w = r * 1.45 * scale
    h = r * 1.85 * scale
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def draw_hand(d, nail_colors, shine=0.0, press_depth=0):
    """nail_colors: list of 4 RGB for index..pinky."""
    # palm + wrist
    capsule(d, (540, 1640), (540, 1560), 150, SKIN)
    capsule(d, (540, 1540), (540, 1330), 185, SKIN)
    capsule(d, *THUMB[:2], THUMB[2], SKIN)
    for (base, tip, r), col in zip(FINGERS, nail_colors):
        dx, dy = tip[0] - base[0], tip[1] - base[1]
        L = math.hypot(dx, dy)
        ux, uy = dx / L, dy / L
        tp = (tip[0], tip[1] + press_depth)
        capsule(d, base, tp, r, SKIN)
        # knuckle shading
        mx, my = base[0] + dx * 0.45, base[1] + dy * 0.45 + press_depth * 0.5
        d.arc([mx - r * 0.6, my - r * 0.4, mx + r * 0.6, my + r * 0.4],
              200, 340, fill=SKIN_DK, width=4)
        rect = nail_rect(tp, r, ux, uy)
        d.ellipse(rect, fill=col, outline=SKIN_DK, width=3)
        if shine > 0:
            x0, y0, x1, y1 = rect
            sw = (x1 - x0) * 0.28
            d.ellipse([x0 + sw * 0.5, y0 + sw * 0.6,
                       x0 + sw * 1.6, y0 + sw * 2.2],
                      fill=(255, 255, 255,
                            int(200 * shine)) if len(col) == 4
                      else tuple(min(255, c + int(120 * shine))
                                 for c in POLISH_HI))


def star(d, cx, cy, r, fill):
    pts = []
    for i in range(8):
        a = math.pi / 4 * i - math.pi / 2
        rr = r if i % 2 == 0 else r * 0.32
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=fill)


def heart(d, cx, cy, s, fill):
    d.ellipse([cx - s, cy - s, cx, cy], fill=fill)
    d.ellipse([cx, cy - s, cx + s, cy], fill=fill)
    d.polygon([(cx - s, cy - s * 0.35), (cx + s, cy - s * 0.35),
               (cx, cy + s * 0.9)], fill=fill)


def sparkles(d, t, seed, area=(80, 250, 1000, 1750), count=14):
    rng = np.random.default_rng(seed)
    for i in range(count):
        x = rng.uniform(area[0], area[2])
        y = rng.uniform(area[1], area[3])
        ph = rng.uniform(0, math.tau)
        a = 0.5 + 0.5 * math.sin(t * 3.0 + ph)
        if a < 0.25:
            continue
        r = 10 + 14 * rng.random()
        star(d, x, y, r * a, (255, 255, 255, int(190 * a)))


def text_pop(img, t, caption, cy=560):
    s = ease_out_back(min(t / 0.45, 1.0))
    d = ImageDraw.Draw(img)
    lines = caption.split("\n")
    size = int(118 * (0.55 + 0.45 * s))
    f = font(size)
    lh = size * 1.18
    y = cy - lh * (len(lines) - 1) / 2
    for ln in lines:
        d.text((W / 2, y), ln, font=f, fill=(255, 255, 255),
               anchor="mm", stroke_width=max(6, size // 11),
               stroke_fill=(20, 10, 40))
        y += lh
    return img


def pill(d, t, label):
    f = font(46)
    tw = d.textlength(label, font=f)
    pw, ph = tw + 90, 92
    x0, y0 = (W - pw) / 2, 200 + 6 * math.sin(t * 2.2)
    d.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=ph / 2,
                        fill=(255, 255, 255, 235))
    d.text((W / 2, y0 + ph / 2), label, font=f, fill=(190, 30, 110),
           anchor="mm")


def progress_dots(d, idx):
    n = len(SCENES)
    gap = 56
    x0 = W / 2 - gap * (n - 1) / 2
    y = 1830
    for i in range(n):
        r = 13 if i == idx else 9
        col = (255, 255, 255, 255) if i <= idx else (255, 255, 255, 90)
        d.ellipse([x0 + i * gap - r, y - r, x0 + i * gap + r, y + r],
                  fill=col)


def draw_check(d, cx, cy, s, col=(70, 220, 120)):
    d.line([(cx - s, cy), (cx - s * 0.2, cy + s * 0.8),
            (cx + s * 1.1, cy - s * 0.9)], fill=col, width=14, joint="curve")


# ------------------------------------------------------- scene animations --


def props_hook(d, t, dur):
    cols = [POLISH if (t * 4 + i) % 4 < 3 else POLISH_HI for i in range(4)]
    draw_hand(d, cols, shine=0.8)
    sparkles(d, t, 1)


def props_prep(d, t, dur):
    draw_hand(d, [BARE] * 4)
    # cuticle pusher sweeping across the fingers
    k = (math.sin(t * 1.6) + 1) / 2
    fi = FINGERS[int(k * 3.999)]
    tip = fi[1]
    capsule(d, (tip[0] + 30, tip[1] - 40), (tip[0] + 170, tip[1] - 230), 16,
            (250, 220, 160), )
    # buffer block oscillating on the middle nail
    bx = 538 + 46 * math.sin(t * 9)
    d.rounded_rectangle([bx - 90, 830, bx + 90, 900], radius=22,
                        fill=(255, 105, 160))
    d.rounded_rectangle([bx - 90, 830, bx + 90, 852], radius=12,
                        fill=(255, 160, 200))
    sparkles(d, t, 2, count=8)


def props_cleanse(d, t, dur):
    draw_hand(d, [BARE] * 4)
    # cotton pad in a circular wipe
    a = t * 4.0
    cx = 540 + 120 * math.cos(a)
    cy = 980 + 50 * math.sin(a)
    d.ellipse([cx - 85, cy - 85, cx + 85, cy + 85], fill=(255, 255, 255, 240))
    d.ellipse([cx - 60, cy - 60, cx + 60, cy + 60],
              outline=(225, 225, 235), width=6)
    # alcohol bottle
    d.rounded_rectangle([840, 760, 960, 980], radius=26, fill=(120, 200, 255))
    d.rectangle([870, 700, 930, 770], fill=(70, 130, 220))
    d.text((900, 870), "70%", font=font(40), fill=(20, 60, 130), anchor="mm")
    # droplets
    for i in range(3):
        dy = ((t * 280 + i * 90) % 260)
        d.ellipse([885 + i * 12 - 9, 990 + dy - 13, 885 + i * 12 + 9,
                   990 + dy + 13], fill=(180, 230, 255, 220))


def props_size(d, t, dur):
    draw_hand(d, [BARE] * 4)
    # a press-on hovering finger to finger, check mark when "placed"
    seg = (t / max(dur, 0.01)) * 4
    i = min(int(seg), 3)
    frac = seg - i
    base, tip, r = FINGERS[i]
    hy = tip[1] - 160 + 60 * min(frac * 2, 1.0)
    rect = [tip[0] - r * 0.9, hy - r * 1.2, tip[0] + r * 0.9, hy + r * 1.2]
    d.ellipse(rect, fill=(255, 235, 240), outline=(230, 160, 190), width=5)
    if frac > 0.55:
        draw_check(d, tip[0] + 95, hy - 40, 30)
    # tiny ruler
    d.rounded_rectangle([120, 900, 170, 1240], radius=14,
                        fill=(255, 220, 120))
    for k in range(8):
        d.line([(120, 930 + k * 40), (148, 930 + k * 40)],
               fill=(180, 130, 40), width=5)


def props_glue(d, t, dur):
    half = dur * 0.45
    pressing = t > half
    cols = [POLISH if pressing else BARE, BARE, BARE, BARE]
    press = 6 * math.sin((t - half) * 10) if pressing and (t - half) < 0.6 \
        else 0
    draw_hand(d, cols, press_depth=press if pressing else 0)
    base, tip, r = FINGERS[0]
    if not pressing:
        # glue bottle + falling drop above the index nail
        bx, by = tip[0] + 10, tip[1] - 200
        d.rounded_rectangle([bx - 55, by - 60, bx + 55, by + 60], radius=20,
                            fill=(255, 255, 255, 240))
        d.polygon([(bx - 18, by + 60), (bx + 18, by + 60), (bx, by + 110)],
                  fill=(230, 230, 240))
        d.text((bx, by - 12), "GLUE", font=font(34), fill=(190, 30, 110),
               anchor="mm")
        dy = (t * 300) % 170
        d.ellipse([tip[0] - 10, by + 120 + dy, tip[0] + 10,
                   by + 146 + dy], fill=(200, 240, 255, 230))
    else:
        # 30s countdown ring around the pressed nail
        frac = min((t - half) / max(dur - half, 0.01), 1.0)
        box = [tip[0] - 110, tip[1] - 110, tip[0] + 110, tip[1] + 110]
        d.arc(box, -90, -90 + 360 * frac, fill=(255, 255, 255), width=14)
        d.text((tip[0], tip[1] - 170), "HOLD 30s", font=font(52),
               fill=(255, 255, 255), anchor="mm", stroke_width=6,
               stroke_fill=(20, 10, 40))


def props_finish(d, t, dur):
    draw_hand(d, [POLISH] * 4, shine=0.5)
    # nail file working the index edge
    base, tip, r = FINGERS[0]
    off = 50 * math.sin(t * 8)
    capsule(d, (tip[0] - 150 + off, tip[1] - 120),
            (tip[0] + 40 + off, tip[1] - 190), 22, (255, 170, 120))
    # shine sweep
    sweep = ((t * 700) % (W + 600)) - 300
    d.line([(sweep, 850), (sweep - 180, 1350)],
           fill=(255, 255, 255, 90), width=70)
    sparkles(d, t, 5, count=10)


def props_outro(d, t, dur):
    draw_hand(d, [POLISH] * 4, shine=0.9)
    rng = np.random.default_rng(11)
    for i in range(7):
        x = rng.uniform(150, 930)
        sp = rng.uniform(120, 240)
        s = rng.uniform(18, 38)
        y = 1500 - ((t * sp + i * 230) % 1300)
        heart(d, x, y, s, (255, 120, 170, 220))
    sparkles(d, t, 6)


PROPS = dict(hook=props_hook, prep=props_prep, cleanse=props_cleanse,
             size=props_size, glue=props_glue, finish=props_finish,
             outro=props_outro)


# ----------------------------------------------------------------- render --


def render(durations, silent_path):
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "fast", "-crf", "21",
           "-pix_fmt", "yuv420p", silent_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total_frames = 0
    for idx, (sc, dur) in enumerate(zip(SCENES, durations)):
        bg = make_gradient(*sc["grad"]).convert("RGB")
        nframes = int(round(dur * FPS))
        for f_i in range(nframes):
            t = f_i / FPS
            img = bg.copy()
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d = ImageDraw.Draw(ov)
            PROPS[sc["key"]](d, t, dur)
            pill(d, t, sc["pill"])
            progress_dots(d, idx)
            img.paste(ov, (0, 0), ov)
            text_pop(img, t, sc["caption"])
            # quick white flash on scene change
            if f_i < 3:
                white = Image.new("RGB", (W, H), (255, 255, 255))
                img = Image.blend(img, white, 0.5 * (1 - f_i / 3))
            proc.stdin.write(img.tobytes())
            total_frames += 1
        print(f"  scene {sc['key']}: {nframes} frames", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode:
        sys.exit("ffmpeg video encode failed")
    return total_frames


def main():
    print("1/4 voiceover...", flush=True)
    segs = make_voice()
    pads = [0.55] * len(segs)
    pads[-1] = 1.2
    voice_path, total = build_voice_track(segs, pads)
    durations = [d + p for (_, d), p in zip(segs, pads)]
    print(f"   total {total:.1f}s", flush=True)

    print("2/4 music...", flush=True)
    music_path = make_music(total)

    print("3/4 rendering frames...", flush=True)
    silent = os.path.join(TMP, "silent.mp4")
    render(durations, silent)

    print("4/4 muxing...", flush=True)
    out = os.path.join(OUT_DIR, "press_on_nails_tutorial.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", silent,
         "-i", voice_path, "-i", music_path,
         "-filter_complex",
         "[1:a]volume=1.0[v];[2:a]volume=0.18[m];"
         "[v][m]amix=inputs=2:duration=first:normalize=0[a]",
         "-map", "0:v", "-map", "[a]", "-c:v", "copy",
         "-c:a", "aac", "-b:a", "160k", "-shortest", out],
        check=True)
    print("done:", out)


if __name__ == "__main__":
    main()
