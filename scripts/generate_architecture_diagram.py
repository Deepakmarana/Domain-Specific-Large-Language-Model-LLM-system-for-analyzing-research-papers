from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs" / "diagrams"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


WIDTH = 1920
HEIGHT = 1080


PALETTE = {
    "bg_top": (245, 248, 255),
    "bg_bottom": (255, 255, 255),
    "ink": (26, 34, 55),
    "muted": (94, 107, 130),
    "navy": (25, 52, 102),
    "blue": (71, 118, 202),
    "cyan": (38, 148, 170),
    "teal": (63, 147, 132),
    "green": (104, 171, 88),
    "orange": (224, 145, 54),
    "purple": (121, 96, 187),
    "lavender": (240, 236, 250),
    "panel": (250, 251, 254),
    "line": (125, 138, 166),
    "white": (255, 255, 255),
    "shadow": (0, 0, 0, 28),
}


FONT_CANDIDATES = {
    "regular": [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ],
    "bold": [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
    ],
}


def load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = "bold" if bold else "regular"
    for candidate in FONT_CANDIDATES[key]:
        path = Path(candidate)
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


FONT_TITLE = load_font(46, bold=True)
FONT_SUBTITLE = load_font(22)
FONT_SECTION = load_font(28, bold=True)
FONT_BOX_TITLE = load_font(24, bold=True)
FONT_BODY = load_font(19)
FONT_SMALL = load_font(16)


def gradient_background() -> Image.Image:
    base = Image.new("RGB", (WIDTH, HEIGHT), PALETTE["white"])
    draw = ImageDraw.Draw(base)
    for y in range(HEIGHT):
        mix = y / HEIGHT
        r = int(PALETTE["bg_top"][0] * (1 - mix) + PALETTE["bg_bottom"][0] * mix)
        g = int(PALETTE["bg_top"][1] * (1 - mix) + PALETTE["bg_bottom"][1] * mix)
        b = int(PALETTE["bg_top"][2] * (1 - mix) + PALETTE["bg_bottom"][2] * mix)
        draw.line((0, y, WIDTH, y), fill=(r, g, b))
    return base


def multiline_center(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font, fill, *, spacing: int = 5) -> None:
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=spacing, align="center")
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = box[0] + ((box[2] - box[0]) - text_w) / 2
    y = box[1] + ((box[3] - box[1]) - text_h) / 2
    draw.multiline_text((x, y), text, font=font, fill=fill, spacing=spacing, align="center")


def rounded_card(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    *,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    title: str,
    body: str,
    header_fill: tuple[int, int, int] | None = None,
    radius: int = 28,
) -> None:
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow)
    sx1, sy1, sx2, sy2 = box[0] + 8, box[1] + 10, box[2] + 8, box[3] + 10
    shadow_draw.rounded_rectangle((sx1, sy1, sx2, sy2), radius=radius, fill=PALETTE["shadow"])
    shadow = shadow.filter(ImageFilter.GaussianBlur(10))
    canvas.alpha_composite(shadow)

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=4)
    header_h = 46
    header_fill = header_fill or outline
    draw.rounded_rectangle((box[0], box[1], box[2], box[1] + header_h), radius=radius, fill=header_fill, outline=header_fill)
    draw.rectangle((box[0], box[1] + header_h - 12, box[2], box[1] + header_h), fill=header_fill)
    multiline_center(draw, (box[0] + 12, box[1] + 2, box[2] - 12, box[1] + header_h + 2), title, FONT_BOX_TITLE, PALETTE["white"])
    if body:
        multiline_center(draw, (box[0] + 18, box[1] + header_h + 14, box[2] - 18, box[3] - 16), body, FONT_BODY, PALETTE["ink"])


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], *, fill: tuple[int, int, int], width: int = 6, head: int = 16) -> None:
    draw.line((start, end), fill=fill, width=width)
    x1, y1 = start
    x2, y2 = end
    if x1 == x2:
        if y2 > y1:
            draw.polygon([(x2, y2), (x2 - head, y2 - head), (x2 + head, y2 - head)], fill=fill)
        else:
            draw.polygon([(x2, y2), (x2 - head, y2 + head), (x2 + head, y2 + head)], fill=fill)
    elif y1 == y2:
        if x2 > x1:
            draw.polygon([(x2, y2), (x2 - head, y2 - head), (x2 - head, y2 + head)], fill=fill)
        else:
            draw.polygon([(x2, y2), (x2 + head, y2 - head), (x2 + head, y2 + head)], fill=fill)


def build_diagram() -> Image.Image:
    img = gradient_background().convert("RGBA")
    draw = ImageDraw.Draw(img)

    multiline_center(draw, (140, 26, WIDTH - 140, 92), "Research LLM System Architecture", FONT_TITLE, PALETTE["navy"])
    multiline_center(
        draw,
        (240, 88, WIDTH - 240, 125),
        "Upload -> preprocess -> classify -> detect claims -> summarize -> answer questions -> benchmark -> visualize",
        FONT_SUBTITLE,
        PALETTE["muted"],
    )

    top_boxes = [
        ((110, 165, 520, 292), "1. User Input", "Streamlit interface\nPDF / TXT upload", PALETTE["panel"], PALETTE["navy"]),
        ((620, 165, 1030, 292), "2. Preprocessing", "Text extraction\nNoise cleanup\nNormalization", (233, 241, 255), PALETTE["blue"]),
        ((1130, 165, 1540, 292), "3. Segmentation", "Section detection\nParagraph grouping\nChunk creation", (232, 246, 245), PALETTE["teal"]),
    ]

    for box, title, body, fill, outline in top_boxes:
        rounded_card(img, box, fill=fill, outline=outline, title=title, body=body)

    # Flow arrows across top
    arrow(draw, (520, 228), (620, 228), fill=PALETTE["line"])
    arrow(draw, (1030, 228), (1130, 228), fill=PALETTE["line"])

    # Core analysis panel
    panel = (120, 360, 1800, 880)
    rounded_card(
        img,
        panel,
        fill=(250, 251, 254),
        outline=PALETTE["navy"],
        title="5. Core Analysis Layer",
        body="",
        header_fill=PALETTE["navy"],
        radius=34,
    )

    module_boxes = [
        ((180, 490, 520, 700), "Section Classification", "BERT + LoRA\nLabels abstract, introduction,\nmethodology, results,\ndiscussion, conclusion", (234, 246, 231), PALETTE["green"]),
        ((580, 490, 920, 700), "Claim Detection", "Rule-based + few-shot\nFinds novelty,\ncontribution, and\nresearch claims", (230, 244, 244), PALETTE["cyan"]),
        ((980, 490, 1320, 700), "Summarization", "T5-small + Prefix Tuning\nBuilds concise\nresearch summaries\nfor uploaded papers", (252, 241, 225), PALETTE["orange"]),
        ((1380, 490, 1720, 700), "Question Answering", "TF-IDF retrieval + FLAN-T5\nAnswers paper-based\nquestions from the\nuploaded document", (232, 241, 255), PALETTE["blue"]),
    ]

    for box, title, body, fill, outline in module_boxes:
        rounded_card(img, box, fill=fill, outline=outline, title=title, body=body, radius=24)

    # segmentation down into panel and modules
    arrow(draw, (1335, 292), (1335, 360), fill=PALETTE["line"])
    for x in (350, 750, 1150, 1550):
        draw.line((x, 430, x, 490), fill=PALETTE["line"], width=5)
        draw.line((350, 430, 1550, 430), fill=PALETTE["line"], width=5)
    arrow(draw, (1335, 360), (1335, 430), fill=PALETTE["line"])
    for x in (350, 750, 1150, 1550):
        arrow(draw, (x, 430), (x, 490), fill=PALETTE["line"])

    # optimization strip
    opt_box = (420, 748, 1500, 830)
    rounded_card(
        img,
        opt_box,
        fill=(243, 238, 252),
        outline=PALETTE["purple"],
        title="6. Optimization / Efficiency",
        body="Dynamic INT8 quantization and latency / memory benchmarking",
        header_fill=PALETTE["purple"],
        radius=22,
    )
    for x in (350, 750, 1150, 1550):
        arrow(draw, (x, 700), (x, 748), fill=PALETTE["line"])

    # rightward output flow
    arrow(draw, (960, 830), (960, 955), fill=PALETTE["line"])
    rounded_card(
        img,
        (460, 915, 1460, 1018),
        fill=(243, 238, 252),
        outline=PALETTE["purple"],
        title="7. Output / Dashboard Delivery",
        body="Summary, claim table, QA responses, section metrics, efficiency report, charts, and JSON export",
        header_fill=PALETTE["purple"],
        radius=24,
    )

    # side annotations
    multiline_center(draw, (50, 500, 120, 700), "Multi-task\nLLM\npipeline", FONT_SECTION, PALETTE["muted"])

    # footer chips
    chip_y = 1032
    chips = [
        (360, "PDF/TXT upload"),
        (700, "PEFT models"),
        (1030, "Quantized inference"),
        (1380, "Streamlit dashboard"),
    ]
    for cx, label in chips:
        x1, x2 = cx - 120, cx + 120
        draw.rounded_rectangle((x1, chip_y, x2, chip_y + 32), radius=16, fill=PALETTE["white"], outline=(218, 224, 238), width=2)
        multiline_center(draw, (x1 + 8, chip_y + 3, x2 - 8, chip_y + 30), label, FONT_SMALL, PALETTE["muted"])

    return img.convert("RGB")


def main() -> None:
    image = build_diagram()
    ppt_path = OUTPUT_DIR / "system_architecture_ppt.png"
    root_copy = ROOT / "system_architecture_ppt.png"
    image.save(ppt_path, quality=95)
    image.save(root_copy, quality=95)
    print(ppt_path)
    print(root_copy)


if __name__ == "__main__":
    main()
