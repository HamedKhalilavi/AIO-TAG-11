"""Tools the assistant can call: colour advice, garment drawing, garment-photo classification."""
import json
from pathlib import Path
from typing import Dict, List

from core.config import BASE_DIR, BEST_MODEL_PATH, CLASS_NAMES

from . import style

OUTPUT_DIR = BASE_DIR / "outputs" / "chat_images"

TOOL_SCHEMAS: List[Dict] = [
    {
        "name": "recommend_colors",
        "description": (
            "Rank garment colours for the user's skin profile and/or score one specific colour. "
            "Skin depth: 1 very light ... 6 deep. Undertone: warm, cool or neutral. If depth/undertone are omitted, "
            "the saved session profile is used. Results are a heuristic, so present them as guidance."),
        "input_schema": {"type": "object", "properties": {
            "garment": {"type": "string", "enum": list(style.GARMENTS)},
            "color": {"type": "string", "description": "Optional colour to score (English name or #rrggbb)."},
            "skin_depth": {"type": "integer", "minimum": 1, "maximum": 6},
            "undertone": {"type": "string", "enum": list(style.UNDERTONES)},
            "top_n": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5}},
            "required": []},
    },
    {
        "name": "generate_garment_image",
        "description": (
            "Draw an illustration of a garment in the requested colour and save it as an image file. "
            "Supported garments: tshirt, shirt, hoodie, dress, pants, skirt, jacket. It is a clean vector drawing, "
            "not a photograph. Tell the user the saved file path."),
        "input_schema": {"type": "object", "properties": {
            "garment": {"type": "string", "enum": list(style.GARMENTS)},
            "color": {"type": "string", "description": "English colour name or #rrggbb."}},
            "required": ["garment", "color"]},
    },
    {
        "name": "classify_garment_image",
        "description": (
            "Run the project's trained CNN on a garment photo attached to the current message and return the presentation condition "
            "(properly_displayed, inside_out, back_side, poorly_positioned) with probabilities."),
        "input_schema": {"type": "object", "properties": {
            "image_number": {"type": "integer", "minimum": 1}}, "required": ["image_number"]},
    },
]

_model_cache = {}


def _load_classifier():
    if "m" in _model_cache:
        return _model_cache["m"]
    import torch  # heavy import kept lazy so chat works without PyTorch
    from core.model import GarmentConditionCNN
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained checkpoint at {BEST_MODEL_PATH}. Run `python main.py --stage train` first.")
    ckpt = torch.load(BEST_MODEL_PATH, map_location="cpu", weights_only=True)
    model = GarmentConditionCNN(num_classes=len(CLASS_NAMES))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    _model_cache["m"] = model
    return model


def classify_garment_image(image_path: str, **_) -> Dict:
    from PIL import Image
    p = Path(image_path).expanduser()
    if not p.is_file():
        return {"error": f"File not found: {image_path}"}
    try:
        from core.dataset import ImageTransformer
        model = _load_classifier()
        with Image.open(p) as im:
            tensor = ImageTransformer(is_training=False)(im)
        return model.predict_single(tensor)
    except ImportError as e:
        return {"error": f"PyTorch is not installed ({e}). Install it with `pip install torch`."}
    except Exception as e:  # missing checkpoint, corrupt image, ...
        return {"error": str(e)}


def recommend_colors(profile: Dict, garment: str = None, color: str = None, skin_depth: int = None,
                     undertone: str = None, top_n: int = 5, **_) -> Dict:
    depth = skin_depth or profile.get("depth")
    under = undertone or profile.get("undertone")
    if not depth or not under:
        return {"error": "Skin profile unknown. Ask the user for skin depth (1-6) and undertone (warm/cool/neutral)."}
    out = {"skin_depth": depth, "undertone": under, "garment": garment}
    hex_c = None
    if color:
        hex_c = style.resolve_color(color)
        out["scored"] = dict(style.score_color(hex_c, depth, under), name=color)
    out["best_colors"] = style.rank_palette(depth, under, top_n, exclude=hex_c)
    return out


def generate_garment_image(garment: str, color: str, **_) -> Dict:
    path = style.render_garment(garment, color, OUTPUT_DIR)
    return {"saved_to": str(path), "garment": garment, "color": style.resolve_color(color)}


def run_tool(name: str, args: Dict, profile: Dict, *, images=()) -> str:
    """Execute a tool and return a JSON string (errors are returned, never raised)."""
    try:
        if name == "recommend_colors":
            res = recommend_colors(profile, **args)
        elif name == "generate_garment_image":
            res = generate_garment_image(**args)
        elif name == "classify_garment_image":
            number = args.get("image_number")
            if type(number) is int and 1 <= number <= len(images):
                res = classify_garment_image(images[number - 1])
            else:
                res = {"error": "Choose an image number from the user's current attachments."}
        else:
            res = {"error": f"Unknown tool {name}"}
    except Exception as e:
        res = {"error": str(e)}
    return json.dumps(res, ensure_ascii=False)
