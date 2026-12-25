"""Extract the supplied teal and gold symbol from the brand artwork."""
from pathlib import Path
import sys

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    source = Image.open(sys.argv[1]).convert("RGB").resize((1024, 1024))
    symbol = source.crop((75, 345, 420, 680)).convert("RGBA")
    pixels = symbol.load()
    for y in range(symbol.height):
        for x in range(symbol.width):
            r, g, b, _ = pixels[x, y]
            teal = min(g - r, b - r)
            gold = min(r - g, g - b)
            strength = max(teal, gold)
            alpha = max(0, min(255, (strength - 12) * 9))
            pixels[x, y] = (r, g, b, alpha)
    symbol = symbol.crop(symbol.getbbox())
    assets = ROOT / "app" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    symbol.save(assets / "logo.png")
    icon = Image.new("RGBA", (256, 256))
    ImageDraw.Draw(icon).rounded_rectangle((0, 0, 255, 255), radius=48, fill="#172229")
    symbol.thumbnail((198, 198), Image.Resampling.LANCZOS)
    icon.alpha_composite(symbol, ((256 - symbol.width) // 2, (256 - symbol.height) // 2))
    target = ROOT / "packaging" / "windows" / "assets" / "app.ico"
    target.parent.mkdir(parents=True, exist_ok=True)
    icon.save(target, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


if __name__ == "__main__":
    main()
