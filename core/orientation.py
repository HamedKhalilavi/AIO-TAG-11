"""Screen for exposed garment interiors with a local vision-language model."""

import base64
import json
import math
import os
from io import BytesIO
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image, ImageOps


MODEL_ALIAS = "fashion-vision-qwen"
INSIDE_THRESHOLD = 0.65
PROMPT = (
    "Is the main garment in this image physically turned inside out? Examine construction details. "
    "Exposed inward seam allowances, inverted pocket bags, exposed inner lining, or a sewn-in care label fixed "
    "on the outside indicate reversal. A rear view, visible collar opening, ordinary garment logo, wrinkles or "
    "a fold alone do not indicate reversal. Choose A for clear visible evidence of reversal. Choose B if you see "
    "the normal outside of the garment, even when folded or viewed from behind. Choose U if uncertain or unable "
    "to see strong visual cues. Answer with only A, B, or U."
)


class OrientationScreen:
    def __init__(self, port, api_key=None):
        self.base_url = f"http://127.0.0.1:{port}"
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.opener = build_opener(ProxyHandler({}))

    @classmethod
    def from_environment(cls):
        port = os.environ.get("FASHION_VISION_ORIENTATION_PORT")
        if port is None:
            return None
        if not port.isdecimal() or not 1 <= int(port) <= 65535:
            raise ValueError("FASHION_VISION_ORIENTATION_PORT must be a local TCP port from 1 to 65535.")
        return cls(int(port), os.environ.get("FASHION_VISION_ORIENTATION_KEY"))

    def ready(self):
        try:
            with self.opener.open(Request(self.base_url + "/health", headers=self.headers), timeout=2) as response:
                return json.load(response).get("status") == "ok"
        except (URLError, OSError, ValueError):
            return False

    def evidence(self, photo):
        photo = ImageOps.exif_transpose(photo).convert("RGB")
        photo.thumbnail((680, 680), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        photo.save(buffer, format="JPEG", quality=89)
        url = "data:image/jpeg;base64," + base64.b64encode(buffer.getbuffer()).decode("ascii")
        body = json.dumps({
            "model": MODEL_ALIAS,
            "temperature": 0.0,
            "max_tokens": 12,
            "logprobs": True,
            "top_logprobs": 8,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": PROMPT},
            ]}],
        }).encode("utf-8")
        request = Request(self.base_url + "/v1/chat/completions", data=body, headers=self.headers)
        try:
            with self.opener.open(request, timeout=120) as response:
                result = json.load(response)
            tokens = result["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            values = dict.fromkeys(("A", "B", "U"), 0.0)
            for token in tokens:
                label = token["token"].strip()
                if label in values:
                    values[label] += math.exp(token["logprob"])
            total = sum(values.values())
            if total < 0.9 or not math.isfinite(total):
                return None
            return {"inside_out_score": values["A"] / total, "uncertain_score": values["U"] / total}
        except (URLError, OSError, ValueError, KeyError, TypeError, IndexError, OverflowError):
            return None


def combine_condition_scores(result, evidence, threshold=INSIDE_THRESHOLD):
    """Set the orientation threshold at the point where Inside Out becomes the top condition."""
    conditional = result["category_probabilities"]
    score = evidence["inside_out_score"]
    inside_odds = score / max(1.0 - score, 1e-8)
    relative_weight = max(conditional.values()) * inside_odds * (1.0 - threshold) / threshold
    total = 1.0 + relative_weight
    scores = {label: value / total for label, value in conditional.items()}
    scores["inside_out"] = relative_weight / total
    prediction = max(scores, key=scores.get)
    result["predicted_condition"] = prediction
    result["confidence"] = scores[prediction]
    result["category_probabilities"] = scores
    result["orientation_evidence"] = evidence
