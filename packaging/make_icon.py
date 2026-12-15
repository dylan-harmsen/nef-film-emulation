"""Draw the app icon (a 35mm frame with sprocket holes) as a multi-size .ico."""

from pathlib import Path

from PIL import Image, ImageDraw

ACCENT = (224, 81, 58, 255)
BG = (24, 22, 21, 255)
HOLE = (24, 22, 21, 255)


def draw(size: int = 1024) -> Image.Image:
    s = size / 256
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([8 * s, 8 * s, 248 * s, 248 * s], radius=52 * s, fill=BG)
    # Film strip
    d.rounded_rectangle([28 * s, 52 * s, 228 * s, 204 * s], radius=14 * s, fill=ACCENT)
    # Sprocket holes, top and bottom rows
    for i in range(6):
        x = 44 * s + i * 32 * s
        for y in (62 * s, 182 * s):
            d.rounded_rectangle([x, y, x + 16 * s, y + 12 * s], radius=3 * s, fill=HOLE)
    # The frame (image area)
    d.rounded_rectangle([48 * s, 84 * s, 208 * s, 172 * s], radius=6 * s, fill=BG)
    # A small sun/highlight with halation ring, hinting at Cinestill
    cx, cy = 156 * s, 116 * s
    d.ellipse([cx - 22 * s, cy - 22 * s, cx + 22 * s, cy + 22 * s], fill=(224, 81, 58, 110))
    d.ellipse([cx - 11 * s, cy - 11 * s, cx + 11 * s, cy + 11 * s], fill=(255, 236, 214, 255))
    return im


if __name__ == "__main__":
    out = Path(__file__).with_name("filmsim.ico")
    big = draw()
    sizes = [16, 24, 32, 48, 64, 128, 256]
    big.resize((256, 256), Image.LANCZOS).save(out, sizes=[(n, n) for n in sizes])
    big.resize((256, 256), Image.LANCZOS).save(out.with_suffix(".png"))
    print(out)
