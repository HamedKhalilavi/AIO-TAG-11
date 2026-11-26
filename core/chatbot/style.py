"""Colour matching (skin tone -> garment colour) and garment illustration.

The scoring is a transparent heuristic (undertone warmth + contrast with skin),
not a trained model. Illustrations are vector drawings rendered to PNG when
CairoSVG is installed, otherwise saved as SVG.
"""
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import ImageColor

# depth 1..6 -> approximate skin lightness (0-1)
SKIN_LIGHTNESS = {1: 0.85, 2: 0.75, 3: 0.62, 4: 0.52, 5: 0.40, 6: 0.25}
UNDERTONES = ("warm", "cool", "neutral")

# name -> hex (candidate palette used for suggestions)
PALETTE: Dict[str, str] = {
    "red": "#d62839", "burgundy": "#7a1633", "pink": "#f06292", "orange": "#f28c28",
    "coral": "#ff7f6e", "yellow": "#f2c230", "mustard": "#c9961a", "green": "#2e8b57",
    "olive": "#7d8a2e", "teal": "#1aa6a6", "blue": "#2b59c3", "navy": "#1f2a5c",
    "purple": "#7b4fc9", "brown": "#7a4a2b", "cream": "#e6d5ae", "white": "#f5f5f5",
    "grey": "#8a8a8a", "black": "#1b1b1b",
}

# multilingual aliases (used by offline mode; the online model passes English names or hex)
COLOR_ALIASES: Dict[str, List[str]] = {
    "red": ["red", "احمر", "أحمر", "قرمز"], "burgundy": ["burgundy", "maroon", "عنابي", "زرشکی"],
    "pink": ["pink", "وردي", "زهري", "صورتی"], "orange": ["orange", "برتقالي", "نارنجی"],
    "coral": ["coral", "مرجاني", "مرجانی"], "yellow": ["yellow", "أصفر", "اصفر", "زرد"],
    "mustard": ["mustard", "خردلي", "خردلی"], "green": ["green", "أخضر", "اخضر", "سبز"],
    "olive": ["olive", "زيتي", "زيتوني", "زیتونی"], "teal": ["teal", "turquoise", "تركوازي", "فيروزي", "فیروزهای"],
    "blue": ["blue", "أزرق", "ازرق", "آبی"], "navy": ["navy", "كحلي", "سرمهای"],
    "purple": ["purple", "violet", "بنفسجي", "بنفش"], "brown": ["brown", "بني", "قهوهای"],
    "cream": ["cream", "beige", "كريمي", "بيج", "کرم", "بژ"], "white": ["white", "أبيض", "ابيض", "سفید"],
    "grey": ["grey", "gray", "رمادي", "خاکستری", "طوسی"], "black": ["black", "أسود", "اسود", "مشکی"],
}

GARMENT_ALIASES: Dict[str, List[str]] = {
    "hoodie": ["hoodie", "sweatshirt", "هودي", "هودی", "سويشيرت", "سویشرت"],
    "tshirt": ["t-shirt", "tshirt", "tee", "تيشيرت", "تي شيرت", "تیشرت", "تی شرت"],
    "dress": ["dress", "gown", "فستان", "لباس", "سارافون"],
    "shirt": ["shirt", "blouse", "قميص", "بلوزة", "پیراهن", "بلوز"],
    "pants": ["trousers", "pants", "jeans", "بنطال", "بنطلون", "شلوار", "جين", "جین"],
    "skirt": ["skirt", "تنورة", "دامن"],
    "jacket": ["jacket", "coat", "blazer", "جاكيت", "معطف", "سترة", "كوت", "کت", "ژاکت", "کاپشن", "مانتو"],
}

_SHAPES = {
    "tshirt": ("M70 30L40 45L20 80L45 92L55 80V175H145V80L155 92L180 80L160 45L130 30Q100 55 70 30Z",
               '<path d="M70 30Q100 55 130 30"/>'),
    "shirt": ("M70 30L40 45L20 80L45 92L55 80V175H145V80L155 92L180 80L160 45L130 30Q100 55 70 30Z",
              '<path d="M70 30L100 62L130 30M100 62V175"/><circle cx="100" cy="90" r="2"/>'
              '<circle cx="100" cy="120" r="2"/><circle cx="100" cy="150" r="2"/>'),
    "hoodie": ("M70 30L38 48L18 150L42 156L55 90V178H145V90L158 156L182 150L162 48L130 30Q100 -2 70 30Z",
               '<path d="M70 30Q100 62 130 30M92 52V82M108 52V82M68 128H132L140 165H60Z"/>'),
    "dress": ("M78 22H122L128 80L172 182H28L72 80Z", '<path d="M72 80H128"/>'),
    "pants": ("M60 20H140L152 185H108L100 75L92 185H48Z", '<path d="M60 34H140M100 34V75"/>'),
    "skirt": ("M62 40H138L174 178H26Z", '<path d="M62 54H138M90 54L66 176M110 54L134 176"/>'),
    "jacket": ("M68 25L32 45L18 155L44 158L55 85V182H145V85L156 158L182 155L168 45L132 25L100 62Z",
               '<path d="M68 25L92 70L100 62L108 70L132 25M100 62V182M66 130H88M112 130H134"/>'
               '<circle cx="106" cy="100" r="2"/><circle cx="106" cy="130" r="2"/>'),
}
GARMENTS = tuple(_SHAPES)


def _norm(s: str) -> str:
    return re.sub(r"[\s\u200c\u200f\-]", "", s.lower().replace("ي", "ی").replace("ك", "ک"))


def find_garment(text: str) -> Optional[str]:
    t = _norm(text)
    for gid in ("hoodie", "tshirt", "dress", "shirt", "pants", "skirt", "jacket"):
        if any(_norm(a) in t for a in GARMENT_ALIASES[gid]):
            return gid
    return None


def find_color(text: str) -> Optional[str]:
    """Return a #rrggbb found in free text (hex or a known colour name in en/ar/fa)."""
    m = re.search(r"#([0-9a-fA-F]{6})\b", text)
    if m:
        return "#" + m.group(1).lower()
    t = _norm(text)
    for name, aliases in COLOR_ALIASES.items():
        if any(_norm(a) in t for a in aliases):
            return PALETTE[name]
    return None


def resolve_color(value: str) -> str:
    """Accept '#abc', '#aabbcc' or any CSS/English colour name; return '#rrggbb'."""
    v = (value or "").strip()
    v = {"gray": "grey"}.get(v.lower(), v)
    if v.lower() in PALETTE:
        return PALETTE[v.lower()]
    try:
        r, g, b = ImageColor.getrgb(v)[:3]
    except ValueError:
        c = find_color(v)
        if c:
            return c
        raise ValueError(f"Unknown colour: {value!r}. Use an English name or a hex code like #7a1633.")
    return "#%02x%02x%02x" % (r, g, b)


def hsl(hex_color: str) -> Tuple[float, float, float]:
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    mx, mn = max(r, g, b), min(r, g, b)
    d, l = mx - mn, (mx + mn) / 2
    h = 0.0
    if d:
        h = (((g - b) / d) % 6 if mx == r else (b - r) / d + 2 if mx == g else (r - g) / d + 4) * 60
    s = d / (1 - abs(2 * l - 1)) if d else 0.0
    return h % 360, s, l


def score_color(hex_color: str, depth: int, undertone: str) -> Dict:
    if depth not in SKIN_LIGHTNESS or undertone not in UNDERTONES:
        raise ValueError("depth must be 1-6 and undertone one of warm/cool/neutral")
    h, s, l = hsl(hex_color)
    warmth = math.cos(math.radians(h - 30))            # +1 orange ... -1 blue
    fit = 0.2 if s < 0.15 else {"warm": warmth, "cool": -warmth, "neutral": 0.4}[undertone]
    contrast = min(1.0, abs(l - SKIN_LIGHTNESS[depth]) / 0.3)
    score = int(round(max(5, min(98, 45 + 30 * fit + 25 * contrast))))
    verdict = "excellent" if score >= 80 else "good" if score >= 65 else "acceptable" if score >= 50 else "low"
    return {"hex": hex_color, "score": score, "verdict": verdict,
            "low_contrast_with_skin": contrast < 0.4}


def rank_palette(depth: int, undertone: str, top_n: int = 5, exclude: Optional[str] = None) -> List[Dict]:
    rows = [dict(score_color(h, depth, undertone), name=n) for n, h in PALETTE.items() if h != exclude]
    return sorted(rows, key=lambda r: -r["score"])[:top_n]


def _shade(hex_color: str, f: float) -> str:
    return "#" + "".join("%02x" % min(255, int(int(hex_color[i:i + 2], 16) * f)) for i in (1, 3, 5))


def garment_svg(garment: str, hex_color: str) -> str:
    if garment not in _SHAPES:
        raise ValueError(f"Unknown garment {garment!r}. Choose from: {', '.join(GARMENTS)}")
    d, detail = _SHAPES[garment]
    dk = _shade(hex_color, 0.62)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 200 200">'
        '<rect width="200" height="200" rx="14" fill="#f3f0ff"/>'
        '<defs><linearGradient id="sh" x1="0" x2="1"><stop offset="0" stop-color="#fff" stop-opacity=".28"/>'
        '<stop offset=".55" stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#000" stop-opacity=".22"/>'
        f'</linearGradient><path id="s" d="{d}"/></defs>'
        f'<use xlink:href="#s" fill="{hex_color}" stroke="{dk}" stroke-width="3" stroke-linejoin="round"/>'
        '<use xlink:href="#s" fill="url(#sh)"/>'
        f'<g fill="none" stroke="{dk}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">{detail}</g></svg>'
    )


def render_garment(garment: str, color: str, out_dir: Path) -> Path:
    """Draw the garment and save PNG (if CairoSVG is available) or SVG. Returns the file path."""
    hex_color = resolve_color(color)
    svg = garment_svg(garment, hex_color)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{garment}_{hex_color[1:]}_{int(time.time() * 1000)}"
    try:
        import cairosvg
        path = out_dir / f"{stem}.png"
        cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=str(path), output_width=768, output_height=768)
    except Exception:  # CairoSVG or the Cairo library missing
        path = out_dir / f"{stem}.svg"
        path.write_text(svg, encoding="utf-8")
    return path
