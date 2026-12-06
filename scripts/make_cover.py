from pathlib import Path
import math
import random

from PIL import Image, ImageDraw, ImageFont


WIDTH = 1200
HEIGHT = 630
BACKGROUND = (9, 9, 11)
GOLD = (199, 174, 106)
CREAM = (228, 218, 186)
WHITE = (244, 244, 245)
ZINC_400 = (161, 161, 170)


def font(path_candidates, size, fallback):
    for path in path_candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


root = Path(__file__).resolve().parents[1]
logo_path = root / "public" / "ner-mark.png"
output_path = root / "public" / "og-cover.png"

image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
pixels = image.load()

for y in range(HEIGHT):
    for x in range(WIDTH):
        glow = math.exp(
            -(((x - 330) / 310) ** 2 + ((y - 315) / 260) ** 2)
        )
        edge = (x / WIDTH) * 0.08
        warm = int(18 * glow - edge * 4)
        pixels[x, y] = (
            max(BACKGROUND[0], 9 + warm),
            max(BACKGROUND[1], 9 + warm),
            max(BACKGROUND[2], 11 + warm),
        )

draw = ImageDraw.Draw(image, "RGBA")

random.seed(24)
for _ in range(46):
    x = random.randint(35, 1165)
    y = random.randint(24, 606)
    radius = random.choice((1, 1, 2))
    alpha = random.randint(45, 115)
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=(199, 174, 106, alpha),
    )

logo = Image.open(logo_path).convert("RGBA")
logo.thumbnail((430, 430), Image.Resampling.LANCZOS)
logo_x = 65
logo_y = (HEIGHT - logo.height) // 2 - 8
image.paste(logo, (logo_x, logo_y), logo)

draw = ImageDraw.Draw(image, "RGBA")

windows_fonts = Path("C:/Windows/Fonts")
title_font = font(
    [
        windows_fonts / "segoeuib.ttf",
        windows_fonts / "arialbd.ttf",
    ],
    68,
    None,
)
subtitle_font = font(
    [
        windows_fonts / "segoeui.ttf",
        windows_fonts / "arial.ttf",
    ],
    30,
    None,
)
tag_font = font(
    [
        windows_fonts / "consolab.ttf",
        windows_fonts / "cour.ttf",
    ],
    22,
    None,
)

text_x = 510
text_y = 190

draw.text(
    (text_x, text_y),
    "NER Explorer",
    font=title_font,
    fill=WHITE,
)

subtitle = "Named Entity Recognition"
draw.text(
    (text_x, text_y + 92),
    subtitle,
    font=subtitle_font,
    fill=GOLD,
)

draw.text(
    (text_x, text_y + 137),
    "on the GMB Corpus",
    font=subtitle_font,
    fill=ZINC_400,
)

tags = [
    ("PER", (184, 93, 91), (255, 248, 246)),
    ("ORG", (99, 122, 50), (247, 250, 236)),
    ("GEO", (56, 117, 83), (242, 251, 246)),
    ("TIM", (44, 117, 108), (242, 251, 250)),
]

tag_x = text_x
tag_y = text_y + 205
for label, background, foreground in tags:
    box = draw.textbbox((0, 0), label, font=tag_font)
    tag_width = box[2] - box[0] + 32
    tag_height = 42
    draw.rounded_rectangle(
        (tag_x, tag_y, tag_x + tag_width, tag_y + tag_height),
        radius=10,
        fill=background + (255,),
        outline=(228, 214, 180, 90),
        width=1,
    )
    label_box = draw.textbbox((0, 0), label, font=tag_font)
    label_x = tag_x + (tag_width - (label_box[2] - label_box[0])) // 2
    label_y = tag_y + (tag_height - (label_box[3] - label_box[1])) // 2 - 2
    draw.text(
        (label_x, label_y),
        label,
        font=tag_font,
        fill=foreground + (255,),
    )
    tag_x += tag_width + 12

draw.rounded_rectangle(
    (65, 552, 1135, 554),
    radius=1,
    fill=(199, 174, 106, 65),
)

image.save(output_path, "PNG", optimize=True)
