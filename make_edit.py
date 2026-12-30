#!/usr/bin/env python3
"""
AI Anime Edit Generator ("THE BEST HOKAGE" — Naruto & Minato)
Follows `script of this edit.txt.txt` and Kito Kawi ("Heroes Vs Villains | Imitadora Slowed") style:

1. [0.00s - 2.15s] Half Naruto picture (left) + Half Minato picture (right) split-screen with glowing divider,
   and center badge text "THE BEST HOKAGE" in the reference image's comic/anime font (Bangers) with
   yellow-to-orange gradient fill, thick black outline, 3D drop shadow, and glowing dual-pink swoosh ring.
2. [2.15s - 4.26s] Without background, Naruto back image (Seventh Hokage cloak cutout) slides up from bottom
   over dark space with golden rim-glow, stops smoothly at center (3.24s), and at the 3.49s/3.75s beat hit
   the full background blasts in behind him with a shockwave flash.
3. [4.26s - 10.70s] Naruto clip edit in the Madara/Kito Kawi reference style:
   beat-synced fast cuts across iconic Naruto forms (Baryon Mode, Six Paths KCM kunai bite, Sage Mode eye open,
   Kurama Chakra cloak, Rasengan clash, Hokage cape), velocity ease-out speed ramps, elastic punch-zooms,
   damped camera shake, RGB chromatic aberration on impacts, 4K CC contrast/glow, and beat flashes.
4. [10.70s - 12.83s] Transition sequence synced to the dramatic pre-drop heartbeat pauses:
   - [10.70s - 11.75s] Minato eye close-up strip slams open horizontally across dark screen with kunai glint.
   - [11.75s - 12.83s] Minato whole picture reveals cleanly (cutout pop + full frame reveal on the 12.28s beat)
     building tension right into the 12.83s bass drop.
5. [12.83s - 23.03s] Minato clip edit in the same high-energy Madara/Kito Kawi style synced to every heavy
   bass hit of the drop (Flying Raijin Rasengan under crescent moon, kunai catch, Raikage dodge, Hokage cloak
   flick & cliff stand, Edo Tensei glare, Rasengan slam), fading out smoothly with the music at 21.6s-23.03s.

Outputs:
- the_best_hokage_edit.mp4 (1080x1080 1:1 square HD @ 30fps — Kito Kawi signature crisp square format)
- the_best_hokage_edit_16x9.mp4 (1280x720 16:9 widescreen HD @ 30fps — native clip aspect ratio)
"""

import math
import os
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE_DIR = "/home/antigravity/ai-edit"
RAW_DIR = os.path.join(BASE_DIR, "extracted", "edit")
WORK_DIR = os.path.join(BASE_DIR, "work")
ASSET_DIR = os.path.join(WORK_DIR, "assets")
FONT_PATH = os.path.join(WORK_DIR, "fonts", "Bangers-Regular.ttf")

AUDIO_PATH = os.path.join(WORK_DIR, "audio_tag", "adio_shreyansh.mp3")
NARUTO_VIDEO = os.path.join(RAW_DIR, "naruto raw clip for edit.mp4")
MINATO_VIDEO = os.path.join(RAW_DIR, "minato raw clip for edit.mp4")

NARUTO_BACK_FRAME = os.path.join(WORK_DIR, "inspect", "detail", "naruto_back_0_5.png")
NARUTO_BACK_CUTOUT = os.path.join(ASSET_DIR, "naruto_back_cutout.png")
NARUTO_PORTRAIT = os.path.join(WORK_DIR, "inspect", "detail", "naruto_front_8_5.png")
NARUTO_BARYON = os.path.join(WORK_DIR, "inspect", "detail", "naruto_baryon_30_5.png")

MINATO_PORTRAIT = os.path.join(WORK_DIR, "inspect", "detail", "minato_face_0_5.png")
MINATO_EYES_FRAME = os.path.join(WORK_DIR, "inspect", "detail", "minato_eyes_14.png")
MINATO_FULL_FRAME = os.path.join(WORK_DIR, "inspect", "detail", "minato_full_25.png")
MINATO_FULL_CUTOUT = os.path.join(ASSET_DIR, "minato_full_cutout.png")
MINATO_RASENGAN_FRAME = os.path.join(WORK_DIR, "inspect", "detail", "minato_rasengan_12.png")

FPS = 30
DURATION = 23.03
TOTAL_FRAMES = int(round(DURATION * FPS))


# ---------------------------------------------------------------------------
# Easing & Math Helpers
# ---------------------------------------------------------------------------
def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def ease_out_cubic(x):
    x = clamp(x)
    return 1.0 - (1.0 - x) ** 3


def ease_out_quint(x):
    x = clamp(x)
    return 1.0 - (1.0 - x) ** 5


def ease_out_back(x, s=1.45):
    x = clamp(x)
    c3 = s + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + s * ((x - 1.0) ** 2)


def ease_in_out_cubic(x):
    x = clamp(x)
    return 4 * x * x * x if x < 0.5 else 1 - ((-2 * x + 2) ** 3) / 2


# ---------------------------------------------------------------------------
# Video Clip Reader Cache (fast random-access subclip sampling with velocity)
# ---------------------------------------------------------------------------
class ClipBank:
    def __init__(self):
        self.cache = {}

    def load_segment(self, path, key, t_start, t_end, max_w=1280):
        if key in self.cache:
            return self.cache[key]
        cap = cv2.VideoCapture(path)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        f0 = max(0, int(t_start * src_fps))
        f1 = int(t_end * src_fps) + 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        frames = []
        for _ in range(f1 - f0):
            ret, fr = cap.read()
            if not ret:
                break
            if fr.shape[1] > max_w:
                nh = int(fr.shape[0] * max_w / fr.shape[1])
                fr = cv2.resize(fr, (max_w, nh), interpolation=cv2.INTER_AREA)
            frames.append(fr)
        cap.release()
        if not frames:
            raise RuntimeError(f"Failed to read segment {key} ({t_start}-{t_end}) from {path}")
        self.cache[key] = (frames, src_fps)
        return frames, src_fps

    def sample_velocity(self, path, key, t_start, t_end, progress, fast_mult=2.2, slow_mult=0.55):
        """
        Samples a subclip with smooth velocity curve (fast burst on beat entry -> smooth slow-mo settle),
        using frame blending between adjacent frames for silky optical-like slow motion.
        """
        frames, _ = self.load_segment(path, key, t_start, t_end)
        n = len(frames)
        if n == 1:
            return frames[0].copy()
        p = clamp(progress)
        # Velocity integral: fast start (ease-out curve through source frames)
        mapped = 0.68 * ease_out_cubic(p) + 0.32 * p
        f_idx = clamp(mapped) * (n - 1)
        i0 = int(math.floor(f_idx))
        i1 = min(n - 1, i0 + 1)
        frac = f_idx - i0
        if frac < 1e-3 or i0 == i1:
            return frames[i0].copy()
        return cv2.addWeighted(frames[i0], 1.0 - frac, frames[i1], frac, 0.0)


# ---------------------------------------------------------------------------
# Visual Styling: Kito Kawi / Madara 4K CC, Glow, Shake, Zoom, RGB Split
# ---------------------------------------------------------------------------
def crop_fill(img_bgr, target_w, target_h, center_x=0.5, center_y=0.5):
    """Scale and crop BGR image to completely fill (target_w, target_h) centered around (center_x, center_y)."""
    h, w = img_bgr.shape[:2]
    scale = max(target_w / w, target_h / h)
    nw = max(target_w, int(round(w * scale)))
    nh = max(target_h, int(round(h * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0 = int(round((nw - target_w) * clamp(center_x)))
    y0 = int(round((nh - target_h) * clamp(center_y)))
    x0 = max(0, min(nw - target_w, x0))
    y0 = max(0, min(nh - target_h, y0))
    return resized[y0 : y0 + target_h, x0 : x0 + target_w]


def crop_fill_rgba(img_rgba, target_w, target_h, scale_mult=1.0):
    """Fit RGBA cutout cleanly centered at desired scale relative to target_h."""
    h, w = img_rgba.shape[:2]
    scale = (target_h / h) * scale_mult
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(img_rgba, (nw, nh), interpolation=cv2.INTER_LINEAR)


def apply_kito_cc(frame_bgr, glow_strength=0.28, vibrance=1.24, contrast=1.14):
    """
    Signature Kito Kawi / Alight Motion 4K Anime CC:
    - Crisp unsharp mask for razor-sharp line art
    - Rich S-curve contrast & saturation boost
    - Soft bloom/glow on bright chakra/highlights
    - Subtle cinematic vignette
    """
    # 1. Line-art sharpen
    blur_small = cv2.GaussianBlur(frame_bgr, (0, 0), 1.4)
    sharp = cv2.addWeighted(frame_bgr, 1.38, blur_small, -0.38, 0)

    # 2. Vibrance / saturation in HSV
    hsv = cv2.cvtColor(sharp, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * vibrance, 0, 255)
    # Slight S-curve on Value
    v = hsv[:, :, 2] / 255.0
    v = np.clip((v - 0.5) * contrast + 0.51, 0.0, 1.0)
    hsv[:, :, 2] = v * 255.0
    graded = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 3. Highlight bloom / anime glow
    if glow_strength > 0.01:
        gray = cv2.cvtColor(graded, cv2.COLOR_BGR2GRAY)
        _, hi_mask = cv2.threshold(gray, 165, 255, cv2.THRESH_TOZERO)
        hi_bgr = cv2.bitwise_and(graded, graded, mask=(hi_mask > 0).astype(np.uint8) * 255)
        bloom = cv2.GaussianBlur(hi_bgr, (0, 0), 14.0)
        graded = cv2.addWeighted(graded, 1.0, bloom, glow_strength, 0)

    return graded


def make_vignette_mask(w, h, strength=0.38):
    Y, X = np.ogrid[:h, :w]
    cx, cy = w / 2.0, h / 2.0
    dist = np.sqrt(((X - cx) / cx) ** 2 + ((Y - cy) / cy) ** 2)
    vig = 1.0 - strength * np.clip((dist - 0.55) / 0.9, 0.0, 1.0) ** 1.6
    return vig[:, :, np.newaxis].astype(np.float32)


def apply_camera_transform(frame_bgr, zoom=1.0, dx=0.0, dy=0.0, angle_deg=0.0):
    """Sub-pixel affine camera zoom, shake translation, and rotational whip with mirrored border wrap (motion tile!)."""
    h, w = frame_bgr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, zoom)
    M[0, 2] += dx
    M[1, 2] += dy
    # BORDER_REFLECT_101 replicates After Effects / Alight Motion "Motion Tile" mirror edges!
    return cv2.warpAffine(frame_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def apply_rgb_split(frame_bgr, shift_px):
    """Chromatic aberration RGB split on heavy beat impacts."""
    s = int(round(shift_px))
    if abs(s) < 1:
        return frame_bgr
    b, g, r = cv2.split(frame_bgr)
    M_r = np.float32([[1, 0, s], [0, 1, -s // 2]])
    M_b = np.float32([[1, 0, -s], [0, 1, s // 2]])
    h, w = frame_bgr.shape[:2]
    r2 = cv2.warpAffine(r, M_r, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    b2 = cv2.warpAffine(b, M_b, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return cv2.merge([b2, g, r2])


def apply_zoom_blur(frame_bgr, amount=0.12, steps=5):
    """Radial impact zoom blur on beat transitions."""
    if amount <= 0.005:
        return frame_bgr
    acc = frame_bgr.astype(np.float32)
    total_w = 1.0
    for i in range(1, steps + 1):
        z = 1.0 + amount * (i / steps)
        w_i = 1.0 - (i / (steps + 1)) * 0.5
        warped = apply_camera_transform(frame_bgr, zoom=z)
        acc += warped.astype(np.float32) * w_i
        total_w += w_i
    return np.clip(acc / total_w, 0, 255).astype(np.uint8)


def overlay_rgba(bg_bgr, fg_rgba, x_center, y_center, opacity=1.0, glow_color=None, glow_alpha=0.0):
    """Composite RGBA cutout onto BGR canvas centered at (x_center, y_center) with optional rim glow."""
    H, W = bg_bgr.shape[:2]
    fh, fw = fg_rgba.shape[:2]
    out = bg_bgr.copy()

    # Optional colored rim glow behind character cutout
    if glow_color is not None and glow_alpha > 0.01:
        alpha_mask = fg_rgba[:, :, 3]
        glow_blur = cv2.GaussianBlur(alpha_mask, (0, 0), 16.0)
        glow_rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
        glow_rgba[:, :, 0] = glow_color[0]
        glow_rgba[:, :, 1] = glow_color[1]
        glow_rgba[:, :, 2] = glow_color[2]
        glow_rgba[:, :, 3] = np.clip(glow_blur.astype(np.float32) * glow_alpha, 0, 255).astype(np.uint8)
        out = overlay_rgba(out, glow_rgba, x_center, y_center, opacity=opacity)

    x0 = int(round(x_center - fw / 2.0))
    y0 = int(round(y_center - fh / 2.0))

    bx0 = max(0, x0)
    by0 = max(0, y0)
    bx1 = min(W, x0 + fw)
    by1 = min(H, y0 + fh)
    if bx0 >= bx1 or by0 >= by1:
        return out

    fx0 = bx0 - x0
    fy0 = by0 - y0
    fx1 = fx0 + (bx1 - bx0)
    fy1 = fy0 + (by1 - by0)

    fg_crop = fg_rgba[fy0:fy1, fx0:fx1]
    alpha = (fg_crop[:, :, 3:4].astype(np.float32) / 255.0) * clamp(opacity)
    fg_bgr = fg_crop[:, :, :3].astype(np.float32)
    bg_crop = out[by0:by1, bx0:bx1].astype(np.float32)
    out[by0:by1, bx0:bx1] = np.clip(fg_bgr * alpha + bg_crop * (1.0 - alpha), 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# Reference Title Badge Renderer ("THE BEST HOKAGE" matching "VILLAINS" badge)
# ---------------------------------------------------------------------------
def build_reference_title_badge(canvas_w, canvas_h, text="THE BEST HOKAGE"):
    """
    Renders the exact Kito Kawi reference title style seen on the audio cover ('VILLAINS'):
    - Swirling pink/coral double-arc anime brush swoosh behind the text
    - Italicized comic display font (Bangers)
    - Golden-yellow top -> rich orange bottom gradient fill
    - Crisp inner cream highlight + bold black comic outline + deep 3D drop shadow
    Returns an RGBA numpy array (BGR-ordered channels + alpha) sized (canvas_h, canvas_w, 4).
    """
    # Render at 2x supersampling for ultra-clean curves and strokes
    ss = 2
    W2, H2 = canvas_w * ss, canvas_h * ss
    badge = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(badge)

    cx, cy = W2 // 2, H2 // 2
    font_size = int(canvas_w * 0.115 * ss)
    font = ImageFont.truetype(FONT_PATH, font_size)

    # 1. Draw the iconic swirling pink/salmon brush ring arcs behind the title (matching reference cover!)
    swoosh_layer = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(swoosh_layer)
    rx = int(canvas_w * 0.29 * ss)
    ry = int(min(canvas_w, canvas_h) * 0.105 * ss)

    # Outer dark outline of swoosh + coral-pink swoosh arcs
    for pad, col, width in [
        (6, (15, 10, 15, 220), int(15 * ss)),
        (0, (255, 118, 138, 245), int(10 * ss)),
        (-3, (255, 185, 195, 200), int(4 * ss)),
    ]:
        bbox1 = [cx - rx - pad, cy - ry - pad, cx + rx + pad, cy + ry + pad]
        sdraw.arc(bbox1, start=192, end=352, fill=col, width=width)
        bbox2 = [cx - int(rx * 0.92) - pad, cy - int(ry * 0.88) - pad, cx + int(rx * 0.95) + pad, cy + int(ry * 0.96) + pad]
        sdraw.arc(bbox2, start=12, end=172, fill=col, width=width)

    # Tilt swoosh -9 degrees for dynamic energy like the reference logo
    swoosh_layer = swoosh_layer.rotate(9, resample=Image.BICUBIC, center=(cx, cy))
    badge = Image.alpha_composite(badge, swoosh_layer)

    # 2. Render text mask to apply vertical yellow -> deep orange gradient fill
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=int(8 * ss))
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = cx - tw // 2 - bbox[0]
    ty = cy - th // 2 - bbox[1]

    # Extruded 3D black shadow + outer stroke layer
    shadow_layer = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(shadow_layer)
    for offset in range(int(7 * ss), 0, -2):
        sh_draw.text(
            (tx + int(offset * 0.65), ty + offset),
            text,
            font=font,
            fill=(10, 8, 12, 245),
            stroke_width=int(7 * ss),
            stroke_fill=(10, 8, 12, 245),
        )
    # Soft outer dark glow so text pops cleanly over bright yellow/white Hokage cloaks
    glow_shadow = shadow_layer.filter(ImageFilter.GaussianBlur(radius=6 * ss))
    badge = Image.alpha_composite(badge, glow_shadow)
    badge = Image.alpha_composite(badge, shadow_layer)

    # Crisp black comic stroke
    stroke_layer = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    st_draw = ImageDraw.Draw(stroke_layer)
    st_draw.text(
        (tx, ty),
        text,
        font=font,
        fill=(15, 12, 15, 255),
        stroke_width=int(6 * ss),
        stroke_fill=(15, 12, 15, 255),
    )
    badge = Image.alpha_composite(badge, stroke_layer)

    # Inner gradient fill mask
    text_mask = Image.new("L", (W2, H2), 0)
    tm_draw = ImageDraw.Draw(text_mask)
    tm_draw.text((tx, ty), text, font=font, fill=255)

    # Build vertical gradient (bright gold-yellow #FFE628 -> vibrant orange #FF7A00)
    grad = np.zeros((H2, W2, 4), dtype=np.uint8)
    y_top = max(0, cy - th // 2)
    y_bot = min(H2 - 1, cy + th // 2)
    span = max(1, y_bot - y_top)
    ys = np.clip((np.arange(H2) - y_top) / span, 0.0, 1.0)[:, np.newaxis]
    grad[:, :, 0] = 255  # R
    grad[:, :, 1] = np.clip(236 * (1.0 - ys) + 112 * ys, 0, 255).astype(np.uint8)  # G
    grad[:, :, 2] = np.clip(38 * (1.0 - ys) + 8 * ys, 0, 255).astype(np.uint8)  # B
    grad[:, :, 3] = np.array(text_mask)

    grad_img = Image.fromarray(grad, mode="RGBA")
    # Slight italic slant (-4 deg shear/rotate) matching reference 'VILLAINS' badge
    badge = Image.alpha_composite(badge, grad_img)
    badge = badge.rotate(2.5, resample=Image.BICUBIC, center=(cx, cy))
    badge_1x = badge.resize((canvas_w, canvas_h), resample=Image.LANCZOS)

    rgba = np.array(badge_1x)
    # Convert RGB -> BGR for OpenCV pipeline
    bgra = rgba[:, :, [2, 1, 0, 3]].copy()
    return bgra


# ---------------------------------------------------------------------------
# Beat Hit Impact Calculator (Madara/Kito Kawi Shake + Zoom + Flash Envelope)
# ---------------------------------------------------------------------------
def beat_impact_state(t, cut_t, cut_dur, strength=1.0, idx=0):
    """
    Computes the Kito Kawi / Madara edit camera state at time t within a cut starting at cut_t:
    - Elastic punch-in zoom that decays smoothly into a subtle drift
    - Damped oscillatory X/Y camera shake + slight whip tilt on entry
    - Rapid white/golden exposure flash at the first ~100ms of the cut
    - Chromatic aberration shift on strong impacts
    """
    dt = max(0.0, t - cut_t)
    p = clamp(dt / max(0.05, cut_dur))

    # Zoom punch: starts zoomed in (e.g. 1.24x), snaps down cleanly, slight push at very end before next cut
    decay = math.exp(-dt * 9.5)
    end_push = 0.08 * (p ** 4)
    zoom = 1.04 + (0.20 * strength) * decay + end_push

    # Damped shake
    shake_env = math.exp(-dt * 14.0) * strength
    dir_sign = 1.0 if (idx % 2 == 0) else -1.0
    dx = math.sin(dt * 68.0 + idx * 1.7) * 24.0 * shake_env * dir_sign
    dy = math.cos(dt * 54.0 + idx * 0.9) * 18.0 * shake_env

    # Subtle rotational whip decaying rapidly
    angle = dir_sign * 2.6 * math.exp(-dt * 12.0) * strength

    # Flash intensity (peaks right on the cut beat)
    flash = 0.42 * strength * math.exp(-dt * 18.0)

    # Chromatic aberration shift
    rgb_shift = 7.0 * strength * math.exp(-dt * 16.0)

    # Radial zoom blur on first 2-3 frames of cut
    zblur = 0.11 * strength * math.exp(-dt * 20.0)

    return zoom, dx, dy, angle, flash, rgb_shift, zblur, p


# ---------------------------------------------------------------------------
# Cut Timelines for Section 3 (Naruto Madara-Style Edit) & Section 5 (Minato Madara-Style Edit)
# Every cut boundary is locked to the exact detected beats of `adio for edit.mp3`!
# ---------------------------------------------------------------------------
NARUTO_CUTS = [
    # (t_start, t_end, clip_ss, clip_ee, strength, center_x, center_y, label)
    (4.26, 4.84, 22.10, 24.60, 1.15, 0.50, 0.42, "Naruto Six Paths KCM Kunai Bite"),
    (4.84, 5.62, 36.80, 39.60, 1.00, 0.50, 0.45, "Naruto Sage Mode Eyes Snap Open"),
    (5.62, 6.40, 29.85, 32.40, 1.15, 0.50, 0.42, "Naruto Baryon Mode Glare"),
    (6.40, 6.97, 10.15, 13.00, 1.05, 0.50, 0.40, "Naruto Baryon Nine-Tails Cloak"),
    (6.97, 7.51, 19.65, 21.90, 1.05, 0.50, 0.42, "Naruto Six Paths Power Up"),
    (7.51, 8.05, 32.80, 34.60, 1.10, 0.50, 0.38, "Naruto Baryon Hand Seal"),
    (8.05, 8.58, 64.80, 67.50, 1.10, 0.50, 0.48, "Naruto Kurama Tails Clash"),
    (8.58, 9.10, 52.80, 55.40, 1.05, 0.50, 0.42, "Naruto Truth-Seeking Orbs"),
    (9.10, 9.65, 73.30, 75.50, 1.10, 0.50, 0.48, "Naruto vs Sasuke Fist Clash"),
    (9.65, 10.19, 61.80, 64.40, 1.25, 0.50, 0.45, "Naruto Kurama Golden Roar"),
    (10.19, 10.70, 0.30, 2.80, 1.10, 0.50, 0.38, "Seventh Hokage Cape Blowing"),
]

MINATO_CUTS = [
    # Synced to the heavy 12.83s bass drop and every kick drum hit through 23.03s!
    (12.83, 13.48, 11.35, 13.80, 1.35, 0.50, 0.42, "Minato Crescent Moon Rasengan"),
    (13.48, 13.90, 13.95, 15.25, 1.20, 0.50, 0.45, "Minato Flying Raijin Kunai Catch"),
    (13.90, 14.44, 2.25, 4.95, 1.30, 0.50, 0.45, "Minato Dodges Raikage Lightning"),
    (14.44, 14.98, 15.35, 17.90, 1.25, 0.50, 0.42, "Minato Hokage Cloak Landing"),
    (14.98, 15.51, 6.90, 9.20, 1.20, 0.55, 0.45, "Minato Tree Branch Teleport"),
    (15.51, 16.04, 0.05, 2.10, 1.25, 0.50, 0.42, "Minato Edo Tensei Smirk"),
    (16.04, 16.57, 18.10, 21.30, 1.20, 0.50, 0.38, "Fourth Hokage Back on Cliff"),
    (16.57, 17.13, 5.15, 6.75, 1.15, 0.50, 0.42, "Minato Hand Seal"),
    (17.13, 17.65, 9.35, 11.20, 1.20, 0.50, 0.40, "Minato Jonin Focus"),
    (17.65, 18.18, 21.60, 24.30, 1.20, 0.50, 0.42, "Minato Side Glare"),
    (18.18, 18.73, 11.60, 13.85, 1.25, 0.50, 0.42, "Minato Rasengan Charge Close"),
    (18.73, 19.25, 2.60, 5.05, 1.25, 0.50, 0.45, "Minato Lightning Flicker"),
    (19.25, 19.78, 15.60, 17.95, 1.30, 0.50, 0.40, "Minato Cloak Sweep"),
    (19.78, 20.40, 24.45, 26.75, 1.25, 0.55, 0.40, "Minato Fourth Hokage Stance"),
    (20.40, 21.27, 26.85, 29.70, 1.30, 0.50, 0.42, "Minato Headband Turn"),
    (21.27, 23.05, 18.20, 21.45, 1.10, 0.50, 0.38, "Fourth Hokage Outro Silhouette"),
]


# ---------------------------------------------------------------------------
# Main Edit Renderer
# ---------------------------------------------------------------------------
def render_edit(out_path, width, height):
    print(f"\n=== Rendering {out_path} ({width}x{height} @ {FPS}fps, {TOTAL_FRAMES} frames) ===")
    bank = ClipBank()

    # Load static high-res images & cutouts
    naruto_split_src = cv2.imread(NARUTO_PORTRAIT, cv2.IMREAD_COLOR)
    naruto_baryon_src = cv2.imread(NARUTO_BARYON, cv2.IMREAD_COLOR)
    minato_split_src = cv2.imread(MINATO_PORTRAIT, cv2.IMREAD_COLOR)
    minato_rasengan_src = cv2.imread(MINATO_RASENGAN_FRAME, cv2.IMREAD_COLOR)

    naruto_back_bg = cv2.imread(NARUTO_BACK_FRAME, cv2.IMREAD_COLOR)
    naruto_back_rgba = cv2.imread(NARUTO_BACK_CUTOUT, cv2.IMREAD_UNCHANGED)

    minato_eyes_src = cv2.imread(MINATO_EYES_FRAME, cv2.IMREAD_COLOR)
    minato_full_bg = cv2.imread(MINATO_FULL_FRAME, cv2.IMREAD_COLOR)
    minato_full_rgba = cv2.imread(MINATO_FULL_CUTOUT, cv2.IMREAD_UNCHANGED)
    minato_cover_slam = cv2.imread(os.path.join(WORK_DIR, "inspect", "minato_cover.jpg"), cv2.IMREAD_COLOR)

    # Pre-grade key still assets with Kito 4K CC
    naruto_split_cc = apply_kito_cc(naruto_split_src, glow_strength=0.30, vibrance=1.25)
    minato_split_cc = apply_kito_cc(minato_split_src, glow_strength=0.25, vibrance=1.22, contrast=1.18)
    naruto_back_bg_cc = apply_kito_cc(naruto_back_bg, glow_strength=0.28, vibrance=1.24)
    minato_eyes_cc = apply_kito_cc(minato_eyes_src, glow_strength=0.26, vibrance=1.22, contrast=1.20)
    minato_full_bg_cc = apply_kito_cc(minato_full_bg, glow_strength=0.30, vibrance=1.28, contrast=1.18)

    # Pre-build reference title badge ("THE BEST HOKAGE") & outro credit badge ("EDITED BY SHREYANSH")
    title_badge = build_reference_title_badge(width, height, "THE BEST HOKAGE")
    outro_badge = build_reference_title_badge(width, height, "EDITED BY SHREYANSH")
    vignette = make_vignette_mask(width, height, strength=0.36)

    # Pre-warm video clip segments
    for idx, c in enumerate(NARUTO_CUTS):
        bank.load_segment(NARUTO_VIDEO, f"N_{idx}", c[2], c[3])
    for idx, c in enumerate(MINATO_CUTS):
        bank.load_segment(MINATO_VIDEO, f"M_{idx}", c[2], c[3])

    # Pipe raw BGR frames directly into FFmpeg with the audio track
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        AUDIO_PATH,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        out_path,
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    half_w = width // 2

    for f_idx in range(TOTAL_FRAMES):
        t = f_idx / FPS
        canvas = np.zeros((height, width, 3), dtype=np.uint8)

        # ===================================================================
        # SECTION 1 [0.00s - 2.15s]:
        # "first in half part naruto picture come and in half minato and
        #  the text show 'the best hokage' in the refrenece image font"
        # ===================================================================
        if t < 2.15:
            # Left half: Naruto slides in from left (0.00 -> 0.55s)
            p_left = ease_out_quint(t / 0.52)
            # Right half: Minato slides in on the first beat (0.20 -> 0.72s)
            p_right = ease_out_quint((t - 0.18) / 0.52)

            # Subtle breathing zoom on both portraits
            z_left = 1.05 + 0.04 * math.sin(t * 1.8)
            z_right = 1.05 + 0.04 * math.cos(t * 1.8)

            if height > width:
                # 9:16 YouTube Shorts / Reels vertical format: Top Half = Naruto, Bottom Half = Minato!
                half_h = height // 2
                top_img = crop_fill(naruto_split_cc, width, half_h, center_x=0.50, center_y=0.38)
                top_img = apply_camera_transform(top_img, zoom=z_left)

                bot_img = crop_fill(minato_split_cc, width, height - half_h, center_x=0.50, center_y=0.42)
                bot_img = apply_camera_transform(bot_img, zoom=z_right)

                # Slide Naruto from left across top half, Minato from right across bottom half
                tx_off = int(round((1.0 - p_left) * (-width)))
                bx_off = int(round((1.0 - p_right) * width))

                if tx_off == 0:
                    canvas[:half_h, :] = top_img
                elif tx_off > -width:
                    canvas[:half_h, : width + tx_off] = top_img[:, -tx_off:]

                if bx_off == 0:
                    canvas[half_h:, :] = bot_img
                elif bx_off < width:
                    canvas[half_h:, bx_off:] = bot_img[:, : width - bx_off]

                # Glowing horizontal split divider across the middle (right behind "THE BEST HOKAGE")
                if t > 0.25:
                    div_alpha = clamp((t - 0.25) / 0.30)
                    glow_w = max(5, int(width * 0.014))
                    overlay_div = canvas.copy()
                    cv2.line(overlay_div, (0, half_h), (width, half_h), (190, 235, 255), glow_w)
                    overlay_div = cv2.GaussianBlur(overlay_div, (0, 0), 6.0)
                    cv2.line(overlay_div, (0, half_h), (width, half_h), (255, 255, 255), max(2, glow_w // 3))
                    canvas = cv2.addWeighted(canvas, 1.0 - 0.85 * div_alpha, overlay_div, 0.85 * div_alpha, 0)
            else:
                left_img = crop_fill(naruto_split_cc, half_w, height, center_x=0.50, center_y=0.40)
                left_img = apply_camera_transform(left_img, zoom=z_left)

                right_img = crop_fill(minato_split_cc, width - half_w, height, center_x=0.50, center_y=0.44)
                right_img = apply_camera_transform(right_img, zoom=z_right)

                # Slide offsets
                lx_off = int(round((1.0 - p_left) * (-half_w)))
                rx_off = int(round((1.0 - p_right) * (width - half_w)))

                if lx_off == 0:
                    canvas[:, :half_w] = left_img
                elif lx_off > -half_w:
                    canvas[:, : half_w + lx_off] = left_img[:, -lx_off:]

                if rx_off == 0:
                    canvas[:, half_w:] = right_img
                elif rx_off < (width - half_w):
                    canvas[:, half_w + rx_off :] = right_img[:, : (width - half_w) - rx_off]

                # Glowing vertical split divider line down the center (like the reference cover!)
                if t > 0.25:
                    div_alpha = clamp((t - 0.25) / 0.30)
                    glow_w = max(4, int(width * 0.012))
                    overlay_div = canvas.copy()
                    cv2.line(overlay_div, (half_w, 0), (half_w, height), (190, 235, 255), glow_w)
                    overlay_div = cv2.GaussianBlur(overlay_div, (0, 0), 5.0)
                    cv2.line(overlay_div, (half_w, 0), (half_w, height), (255, 255, 255), max(2, glow_w // 3))
                    canvas = cv2.addWeighted(canvas, 1.0 - 0.85 * div_alpha, overlay_div, 0.85 * div_alpha, 0)

            # Beat pulse at 0.55s & 1.10s & 1.64s
            beat_pulse = 0.0
            for bt in (0.55, 1.10, 1.64):
                if t >= bt:
                    beat_pulse += 0.06 * math.exp(-(t - bt) * 10.0)
            if beat_pulse > 0.003:
                canvas = apply_camera_transform(canvas, zoom=1.0 + beat_pulse)

            # Reference font title badge "THE BEST HOKAGE" pops in with elastic bounce at t=0.50s (on 0.55s beat)
            if t >= 0.45:
                tp = clamp((t - 0.45) / 0.42)
                t_scale = ease_out_back(tp, s=1.65)
                t_scale = max(0.05, t_scale + beat_pulse * 0.7)
                bw = max(1, int(round(width * t_scale)))
                bh = max(1, int(round(height * t_scale)))
                scaled_badge = cv2.resize(title_badge, (bw, bh), interpolation=cv2.INTER_LINEAR)
                canvas = overlay_rgba(canvas, scaled_badge, width / 2.0, height / 2.0, opacity=clamp(tp * 2.2))

            # Quick whip-zoom transition out into black at 1.98 -> 2.15s
            if t > 1.98:
                out_p = (t - 1.98) / 0.17
                canvas = apply_camera_transform(canvas, zoom=1.0 + 0.35 * (out_p ** 2))
                canvas = apply_zoom_blur(canvas, amount=0.14 * out_p)
                canvas = (canvas.astype(np.float32) * (1.0 - out_p * 0.85)).astype(np.uint8)

        # ===================================================================
        # SECTION 2 [2.15s - 4.26s]:
        # "then without backgrouund naruto back image come and from down sliding
        #  when it stop at center then background come"
        # ===================================================================
        elif t < 4.26:
            # Phase A (2.15s -> 3.24s): Pure dark backgroundless space with subtle floating embers/grid,
            # Naruto Seventh Hokage back cutout slides UP from bottom and stops cleanly at center at 3.24s!
            # Phase B (3.24s -> 3.49s): Stopped at center without background (brief dramatic hold!)
            # Phase C (3.49s -> 4.26s): Background blasts in behind him with radial reveal & shockwave flash!
            slide_p = ease_out_cubic((t - 2.15) / (3.24 - 2.15))

            # Prepare matched full frame & cutout so character aligns 1:1 with the background!
            full_bg = crop_fill(naruto_back_bg_cc, width, height, center_x=0.50, center_y=0.50)

            # Crop cutout using exact same geometry as crop_fill(naruto_back_bg_cc)
            sh, sw = naruto_back_rgba.shape[:2]
            sc = max(width / sw, height / sh)
            nw, nh = max(width, int(round(sw * sc))), max(height, int(round(sh * sc)))
            cut_resized = cv2.resize(naruto_back_rgba, (nw, nh), interpolation=cv2.INTER_LINEAR)
            x0 = max(0, min(nw - width, int(round((nw - width) * 0.50))))
            y0 = max(0, min(nh - height, int(round((nh - height) * 0.50))))
            cut_cropped = cut_resized[y0 : y0 + height, x0 : x0 + width]

            # Subtle dark studio atmosphere before background arrives (still clearly "without background")
            dark_space = np.zeros((height, width, 3), dtype=np.uint8)
            # Soft radial warm spotlight in dark space
            Y, X = np.ogrid[:height, :width]
            r2 = ((X - width / 2.0) / (width * 0.55)) ** 2 + ((Y - height * 0.55) / (height * 0.55)) ** 2
            spot = np.clip(1.0 - r2, 0.0, 1.0) ** 2.2
            dark_space[:, :, 2] = (spot * 34).astype(np.uint8)  # subtle warm red-orange aura
            dark_space[:, :, 1] = (spot * 18).astype(np.uint8)
            dark_space[:, :, 0] = (spot * 10).astype(np.uint8)

            if t < 3.44:
                bg_layer = dark_space
                rim_alpha = 0.75
            else:
                # Background comes in right after Naruto stops at center!
                bg_p = ease_out_quint((t - 3.44) / 0.34)
                # Circular shockwave reveal from center behind Naruto
                dist = np.sqrt(((X - width / 2.0) / (width * 0.72)) ** 2 + ((Y - height / 2.0) / (height * 0.72)) ** 2)
                radius = bg_p * 1.25
                mask = np.clip((radius - dist) / 0.14 + 0.5, 0.0, 1.0)[:, :, np.newaxis].astype(np.float32)
                bg_layer = np.clip(full_bg.astype(np.float32) * mask + dark_space.astype(np.float32) * (1.0 - mask), 0, 255).astype(np.uint8)
                rim_alpha = 0.75 * (1.0 - bg_p * 0.85)

            # Vertical slide from bottom: starts completely below frame (+height*0.95), settles at center (height/2)
            y_center = (height / 2.0) + (1.0 - slide_p) * (height * 0.95)
            canvas = overlay_rgba(
                bg_layer,
                cut_cropped,
                width / 2.0,
                y_center,
                opacity=1.0,
                glow_color=(60, 175, 255),  # warm golden-orange BGR rim glow
                glow_alpha=rim_alpha,
            )

            # Impact punch + flash when background slams in at t=3.49s!
            if t >= 3.44:
                dt_bg = t - 3.44
                z_punch = 1.0 + 0.12 * math.exp(-dt_bg * 9.0) + (0.18 * ((max(0.0, t - 4.02) / 0.24) ** 2))
                sh_x = math.sin(dt_bg * 60.0) * 14.0 * math.exp(-dt_bg * 13.0)
                sh_y = math.cos(dt_bg * 50.0) * 10.0 * math.exp(-dt_bg * 13.0)
                canvas = apply_camera_transform(canvas, zoom=z_punch, dx=sh_x, dy=sh_y)
                fl = 0.45 * math.exp(-dt_bg * 14.0)
                if fl > 0.01:
                    canvas = np.clip(canvas.astype(np.float32) + 255.0 * fl, 0, 255).astype(np.uint8)

        # ===================================================================
        # SECTION 3 [4.26s - 10.70s]:
        # "then naruto clip start edit that clip like madrada edit that was in refrence"
        # ===================================================================
        elif t < 10.70:
            cut_idx = 0
            for i, c in enumerate(NARUTO_CUTS):
                if c[0] <= t < c[1] or i == len(NARUTO_CUTS) - 1:
                    cut_idx = i
                    if c[0] <= t < c[1]:
                        break
            t0, t1, ss, ee, strength, cx_bias, cy_bias, _ = NARUTO_CUTS[cut_idx]
            cut_dur = t1 - t0
            zoom, dx, dy, angle, flash, rgb_shift, zblur, p = beat_impact_state(t, t0, cut_dur, strength, cut_idx)

            raw_frame = bank.sample_velocity(NARUTO_VIDEO, f"N_{cut_idx}", ss, ee, p)
            framed = crop_fill(raw_frame, width, height, center_x=cx_bias, center_y=cy_bias)
            cc_frame = apply_kito_cc(framed, glow_strength=0.32, vibrance=1.28, contrast=1.16)
            moved = apply_camera_transform(cc_frame, zoom=zoom, dx=dx, dy=dy, angle_deg=angle)
            if zblur > 0.012:
                moved = apply_zoom_blur(moved, amount=zblur, steps=4)
            if rgb_shift >= 1.2:
                moved = apply_rgb_split(moved, rgb_shift)
            if flash > 0.01:
                # Warm golden-white flash for Naruto
                flash_col = np.array([215.0, 240.0, 255.0], dtype=np.float32)
                moved = np.clip(moved.astype(np.float32) + flash_col * flash, 0, 255).astype(np.uint8)
            canvas = moved

        # ===================================================================
        # SECTION 4 [10.70s - 12.83s]:
        # "and then after minata eye come then hol picture"
        # Synced to the dramatic pre-drop beat pauses (10.70s, 11.22s, 11.75s, 12.28s -> 12.83s drop)!
        # ===================================================================
        elif t < 12.83:
            if t < 11.75:
                # PART 4A [10.70s - 11.75s]: "minata eye come"
                # Iconic anime eye-bar manga slit slams open horizontally across pitch-black screen,
                # showing Minato's intense eyes behind his Flying Raijin kunai, expanding slightly on 11.22s beat!
                dt_eye = t - 10.70
                open_p = ease_out_back(dt_eye / 0.34, s=1.35)

                # Base eye frame: in 9:16 vertical, scale by width so BOTH left & right eyes fit inside 1080px width!
                eh, ew = minato_eyes_cc.shape[:2]
                e_scale = max(width * 1.16 / ew, (height * 0.42) / eh)
                enw, enh = int(round(ew * e_scale)), int(round(eh * e_scale))
                eye_res = cv2.resize(minato_eyes_cc, (enw, enh), interpolation=cv2.INTER_LINEAR)
                # In minato_eyes_14.png, Minato's eyes sit at x=0.50, y=0.145
                eye_canvas = np.zeros((height, width, 3), dtype=np.uint8)
                ex0 = (width // 2) - int(round(enw * 0.50))
                ey0 = (height // 2) - int(round(enh * 0.165))
                # Paste eye_res onto eye_canvas centered right on his eyes
                bx0, by0 = max(0, ex0), max(0, ey0)
                bx1, by1 = min(width, ex0 + enw), min(height, ey0 + enh)
                if bx1 > bx0 and by1 > by0:
                    eye_canvas[by0:by1, bx0:bx1] = eye_res[by0 - ey0 : by1 - ey0, bx0 - ex0 : bx1 - ex0]

                # Subtle push-in zoom + beat pulse at 11.22s
                pulse_1122 = 0.08 * math.exp(-max(0.0, t - 11.22) * 12.0) if t >= 11.22 else 0.0
                eye_centered = apply_camera_transform(
                    eye_canvas,
                    zoom=1.04 + 0.07 * (dt_eye / 1.05) + pulse_1122,
                    dx=math.sin(dt_eye * 55.0) * 10.0 * math.exp(-dt_eye * 12.0),
                )

                # Horizontal anime eye-panel letterbox slit centered vertically
                slit_ratio = 0.105 if height > width else 0.165
                band_half_h = int(round(height * (slit_ratio * clamp(open_p) + 0.030 * pulse_1122)))
                cy_mid = height // 2
                y_top = max(0, cy_mid - band_half_h)
                y_bot = min(height, cy_mid + band_half_h)

                # Pure dark manga bars above & below + razor-sharp glowing eye strip in center
                canvas = np.zeros_like(eye_centered)
                if y_bot > y_top:
                    canvas[y_top:y_bot, :] = eye_centered[y_top:y_bot, :]
                    # Glowing gold/cyan border lines framing the eye slit
                    border_col = (140, 235, 255)
                    cv2.line(canvas, (0, y_top), (width, y_top), border_col, max(3, height // 260))
                    cv2.line(canvas, (0, y_bot - 1), (width, y_bot - 1), border_col, max(3, height // 260))

                # Entry flash at 10.70s & heartbeat flash at 11.22s
                fl_eye = 0.35 * math.exp(-dt_eye * 16.0) + (0.28 * math.exp(-max(0.0, t - 11.22) * 16.0) if t >= 11.22 else 0.0)
                if fl_eye > 0.01:
                    canvas = np.clip(canvas.astype(np.float32) + 255.0 * fl_eye, 0, 255).astype(np.uint8)

            else:
                # PART 4B [11.75s - 12.83s]: "then hol picture" (Minato whole picture reveal!)
                # At 11.75s beat: Eye bar explodes open to reveal Minato's whole full-body Fourth Hokage picture!
                # At 12.28s beat: Second pre-drop impact pulse + aura glow charging up into the 12.83s drop!
                dt_hol = t - 11.75
                expand_p = ease_out_quint(dt_hol / 0.32)

                full_minato = crop_fill(minato_full_bg_cc, width, height, center_x=0.56, center_y=0.45)

                # Also prepare Minato cutout for dramatic pop-out depth & cyan/gold Flying Raijin aura
                mh, mw = minato_full_rgba.shape[:2]
                msc = max(width / mw, height / mh)
                mnw, mnh = max(width, int(round(mw * msc))), max(height, int(round(mh * msc)))
                mcut_res = cv2.resize(minato_full_rgba, (mnw, mnh), interpolation=cv2.INTER_LINEAR)
                mx0 = max(0, min(mnw - width, int(round((mnw - width) * 0.56))))
                my0 = max(0, min(mnh - height, int(round((mnh - height) * 0.45))))
                mcut_crop = mcut_res[my0 : my0 + height, mx0 : mx0 + width]

                # Slit expands from eye-strip height to 100% full screen height ("whole picture")
                band_half = int(round(height * (0.12 + 0.40 * expand_p)))
                cy_mid = height // 2
                y_top = max(0, cy_mid - band_half)
                y_bot = min(height, cy_mid + band_half)

                # Compose background + glowing Minato whole figure
                aura_pulse = 0.45 + (0.45 * math.exp(-max(0.0, t - 12.28) * 8.0) if t >= 12.28 else 0.0)
                composed_full = overlay_rgba(
                    full_minato,
                    mcut_crop,
                    width / 2.0,
                    height / 2.0,
                    opacity=1.0,
                    glow_color=(255, 220, 110),  # Flying Raijin cyan-gold glow
                    glow_alpha=aura_pulse,
                )

                canvas = np.zeros_like(composed_full)
                canvas[y_top:y_bot, :] = composed_full[y_top:y_bot, :]
                if y_top > 0:
                    cv2.line(canvas, (0, y_top), (width, y_top), (180, 240, 255), 3)
                    cv2.line(canvas, (0, y_bot - 1), (width, y_bot - 1), (180, 240, 255), 3)

                # Camera punch at 11.75s & pre-drop charge zoom at 12.28s -> 12.83s
                z_hol = 1.03 + 0.14 * math.exp(-dt_hol * 10.0)
                if t >= 12.28:
                    dt_pre = t - 12.28
                    z_hol += 0.12 * math.exp(-dt_pre * 10.0) + 0.22 * ((dt_pre / 0.55) ** 3)
                sh_x = math.sin(dt_hol * 62.0) * 14.0 * math.exp(-dt_hol * 13.0)
                canvas = apply_camera_transform(canvas, zoom=z_hol, dx=sh_x)

                fl_hol = 0.38 * math.exp(-dt_hol * 16.0) + (0.35 * math.exp(-max(0.0, t - 12.28) * 14.0) if t >= 12.28 else 0.0)
                if fl_hol > 0.01:
                    canvas = np.clip(canvas.astype(np.float32) + 255.0 * fl_hol, 0, 255).astype(np.uint8)

        # ===================================================================
        # SECTION 5 [12.83s - 23.03s]:
        # "then it clip start then edit ike madra clip"
        # Heavy bass drop at 12.83s! Maximum Kito Kawi / Madara impact edit!
        # ===================================================================
        else:
            cut_idx = 0
            for i, c in enumerate(MINATO_CUTS):
                if c[0] <= t < c[1] or i == len(MINATO_CUTS) - 1:
                    cut_idx = i
                    if c[0] <= t < c[1]:
                        break
            t0, t1, ss, ee, strength, cx_bias, cy_bias, _ = MINATO_CUTS[cut_idx]
            cut_dur = t1 - t0
            zoom, dx, dy, angle, flash, rgb_shift, zblur, p = beat_impact_state(t, t0, cut_dur, strength, cut_idx)

            raw_frame = bank.sample_velocity(MINATO_VIDEO, f"M_{cut_idx}", ss, ee, p)
            framed = crop_fill(raw_frame, width, height, center_x=cx_bias, center_y=cy_bias)
            cc_frame = apply_kito_cc(framed, glow_strength=0.35, vibrance=1.30, contrast=1.18)
            moved = apply_camera_transform(cc_frame, zoom=zoom, dx=dx, dy=dy, angle_deg=angle)
            if zblur > 0.012:
                moved = apply_zoom_blur(moved, amount=zblur, steps=5)
            if rgb_shift >= 1.2:
                moved = apply_rgb_split(moved, rgb_shift)
            if flash > 0.01:
                # Cool cyan-white Rasengan/Flying Raijin flash for Minato
                flash_col = np.array([255.0, 245.0, 215.0], dtype=np.float32)
                moved = np.clip(moved.astype(np.float32) + flash_col * flash, 0, 255).astype(np.uint8)
            canvas = moved

            # Clean fade + "EDITED BY SHREYANSH" outro tag synced directly to the 21.62s voice tag!
            if t >= 21.58:
                bg_fade = clamp(1.0 - (t - 21.58) / 1.38)
                canvas = (canvas.astype(np.float32) * bg_fade).astype(np.uint8)
                tp_out = clamp((t - 21.58) / 0.34)
                out_scale = 0.78 * max(0.08, ease_out_back(tp_out, s=1.45))
                obw = max(1, int(round(width * out_scale)))
                obh = max(1, int(round(height * out_scale)))
                scaled_outro = cv2.resize(outro_badge, (obw, obh), interpolation=cv2.INTER_LINEAR)
                out_opacity = clamp(tp_out * 2.5) * clamp((22.98 - t) / 0.25)
                canvas = overlay_rgba(canvas, scaled_outro, width / 2.0, height / 2.0, opacity=out_opacity)

        # Global subtle cinematic vignette
        canvas = np.clip(canvas.astype(np.float32) * vignette, 0, 255).astype(np.uint8)

        proc.stdin.write(canvas.tobytes())
        if f_idx % 150 == 0 or f_idx == TOTAL_FRAMES - 1:
            print(f"  Progress: frame {f_idx+1}/{TOTAL_FRAMES} ({t:.2f}s / {DURATION:.2f}s)")

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace")
    ret = proc.wait()
    if ret != 0:
        print("FFmpeg error:\n", stderr_out[-1500:], file=sys.stderr)
        raise RuntimeError(f"FFmpeg exited with code {ret}")
    print(f"Successfully rendered: {out_path} ({os.path.getsize(out_path) / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    out_reel = os.path.join(BASE_DIR, "the_best_hokage_edit_9x16.mp4")
    out_main = os.path.join(BASE_DIR, "the_best_hokage_edit.mp4")
    render_edit(out_reel, 1080, 1920)
    # Also update the default main file so the_best_hokage_edit.mp4 is now 9:16 (1080x1920)
    import shutil
    shutil.copy2(out_reel, out_main)
    print(f"Updated {out_main} to 9:16 (1080x1920)")
