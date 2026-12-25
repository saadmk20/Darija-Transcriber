#!/usr/bin/env python
"""Generate the Windows application icon (``packaging/windows/assets/app.ico``).

Requires Pillow (already present in the development environment as a transitive
dependency). The generated icon is committed to the repository so builds do
not need to regenerate it.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
ICON_PATH = ROOT / "packaging" / "windows" / "assets" / "app.ico"
SIZES = [256, 128, 64, 48, 32, 16]


def _rounded_mask(size: int, radius: int) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size - 1, size - 1), radius=radius, fill=255)
    return mask


def build_icon() -> Image.Image:
    scale = 4
    size = 256 * scale
    top = (22, 38, 66)
    bottom = (10, 112, 112)
    gradient = Image.new("RGB", (size, size))
    pixels = gradient.load()
    for y in range(size):
        t = y / (size - 1)
        color = tuple(int(round(top[i] + (bottom[i] - top[i]) * t)) for i in range(3))
        for x in range(size):
            pixels[x, y] = color
    mask = _rounded_mask(size, radius=int(size * 0.22))
    icon = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    icon.paste(gradient, (0, 0), mask)

    draw = ImageDraw.Draw(icon)
    # Waveform bars: cream/amber on the teal-indigo background.
    heights = [0.24, 0.44, 0.70, 0.90, 0.62, 0.40, 0.26]
    bar_width = size * 0.070
    gap = size * 0.052
    total_width = len(heights) * bar_width + (len(heights) - 1) * gap
    x = (size - total_width) / 2
    for i, h in enumerate(heights):
        bar_height = size * 0.62 * h
        y0 = (size - bar_height) / 2
        fill = (250, 214, 120, 255) if i == 3 else (248, 244, 232, 255)
        draw.rounded_rectangle(
            (x, y0, x + bar_width, y0 + bar_height),
            radius=bar_width / 2,
            fill=fill,
        )
        x += bar_width + gap

    # Thin accent baseline under the waveform.
    line_y = size * 0.80
    draw.rounded_rectangle(
        (size * 0.22, line_y, size * 0.78, line_y + size * 0.022),
        radius=size * 0.011,
        fill=(250, 214, 120, 200),
    )
    return icon


def main() -> int:
    master = build_icon()
    ICON_PATH.parent.mkdir(parents=True, exist_ok=True)
    frames = [master.resize((s, s), Image.Resampling.LANCZOS) for s in SIZES]
    frames[0].save(ICON_PATH, format="ICO", sizes=[(s, s) for s in SIZES], append_images=frames[1:])
    print(f"Wrote {ICON_PATH} ({ICON_PATH.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
