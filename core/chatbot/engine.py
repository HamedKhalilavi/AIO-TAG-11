"""Conversation engine: Claude API + tool loop, with a limited offline fallback."""
import base64
import io
import json
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional

from core.config import EVALUATION_METRICS_PATH

from . import style
from .i18n import DEFAULT_LANG, norm_lang, t
from .tools import OUTPUT_DIR, TOOL_SCHEMAS, run_tool

DEFAULT_MODEL = os.getenv("CHATBOT_MODEL") or "claude-sonnet-5-5"
DEFAULT_MAX_TOKENS = 4096
MAX_TOOL_ROUNDS = 8
MAX_HISTORY_MESSAGES = 80


def _project_facts() -> str:
    facts = ("Fashion Vision AI classifies a garment photo into four presentation conditions: properly_displayed, "
             "inside_out, back_side, poorly_positioned. It is a custom PyTorch CNN (4 conv blocks, 128x128 input) "
             "trained on a balanced DeepFashion subset, built by Team NEXORA for IWAi London 2026.")
    try:
        m = json.loads(Path(EVALUATION_METRICS_PATH).read_text(encoding="utf-8"))
        pc = {k: round(v["recall"], 2) for k, v in m["per_class"].items() if isinstance(v, dict) and "recall" in v}
        facts += (f" Measured test results ({m['total_test_samples']} images): accuracy {m['test_accuracy']:.0%}, "
                  f"macro F1 {m['f1_macro']:.2f}; per-class recall {pc}. Quote only these measured numbers.")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        facts += " Evaluation metrics are unavailable. Avoid quoting accuracy figures."
    return facts


def build_system_prompt(lang: str, profile: Dict) -> str:
    if lang == DEFAULT_LANG:
        lang_rule = "Default to British English (en-GB spelling and vocabulary)."
    elif lang == "en-US":
        lang_rule = "Reply in American English."
    else:
        lang_rule = f"The user prefers replies in this language: {lang}. Use it unless they ask otherwise."
    skin = (f"Saved skin profile: depth {profile['depth']}/6, undertone {profile['undertone']}."
            if profile.get("depth") and profile.get("undertone") else "No skin profile saved yet.")
    return f"""You are NEXORA Assistant, the built-in assistant of the Fashion Vision AI project.

Scope: you are a capable general-purpose assistant. Answer questions on any topic thoroughly and accurately, within safe and legal limits. You are especially strong at fashion, styling, colour theory and explaining this project. Project facts: {_project_facts()}

Language: {lang_rule} If the user writes in another language, answer in that language (Arabic, Persian, French, German, Spanish, Turkish, Chinese, Russian and others). Use correct native script and natural phrasing.

Tools: use recommend_colors for skin-tone colour advice, generate_garment_image when the user wants to see a garment in a colour, and classify_garment_image for an image attached to the current message. Number attachments starting at 1. After generating an image, tell the user the saved file path. If a tool returns an error, explain it plainly and offer a next step. If skin depth or undertone is unknown and needed, ask one short question (or, if the user attached a selfie, offer a cautious estimate and ask them to confirm).
{skin}

Honesty: never claim a tool ran unless you called it. Colour advice is a heuristic and drawings are vector illustrations, not photographs; say so briefly when relevant. Never invent accuracy figures or data. Keep answers clear and appropriately concise; use lists only when they help."""


def _image_block(path: str) -> Dict:
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((1568, 1568))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.b64encode(buf.getvalue()).decode()}}


def _blocks_to_params(content) -> List[Dict]:
    out = []
    for b in content:
        if b.type == "text":
            out.append({"type": "text", "text": b.text})
        elif b.type == "tool_use":
            out.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        elif b.type in ("thinking", "redacted_thinking"):
            out.append(b.model_dump(exclude_none=True))
    return out


class ChatEngine:
    def __init__(self, lang: str = DEFAULT_LANG, model: str = None, api_key: str = None, client=None):
        self.lang = norm_lang(lang)
        self.model = model or DEFAULT_MODEL
        self.profile: Dict = {}
        self.messages: List[Dict] = []
        self.files: List[str] = []
        self.client = client
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if self.client is None and key:
            import anthropic
            self.client = anthropic.Anthropic(api_key=key)
        self.max_tokens = DEFAULT_MAX_TOKENS
        if self.online:
            try:
                self.max_tokens = int(os.getenv("CHATBOT_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)))
                if self.max_tokens < 1:
                    raise ValueError
            except ValueError as exc:
                raise ValueError("CHATBOT_MAX_TOKENS must be a positive integer.") from exc

    @property
    def online(self) -> bool:
        return self.client is not None

    def reset(self):
        self.messages.clear()
        self.files.clear()

    def set_skin(self, depth: int, undertone: str):
        if depth not in style.SKIN_LIGHTNESS or undertone not in style.UNDERTONES:
            raise ValueError("bad skin profile")
        self.profile = {"depth": depth, "undertone": undertone}

    # ---------------------------------------------------------------- history
    @staticmethod
    def _trim(messages):
        """Drop the oldest turns, always cutting at a plain user message so tool pairs stay intact."""
        cut = max(0, len(messages) - MAX_HISTORY_MESSAGES)
        while cut < len(messages):
            m = messages[cut]
            if m["role"] == "user" and (isinstance(m["content"], str) or
                                        all(b.get("type") != "tool_result" for b in m["content"])):
                break
            cut += 1
        return messages[cut:]

    # ------------------------------------------------------------------- chat
    def ask(self, text: str, images: Optional[List[str]] = None,
            on_text: Callable[[str], None] = None, on_file: Callable[[str], None] = None) -> str:
        """Send a message; stream text via on_text; return the full reply. Raises API errors to the caller."""
        on_text = on_text or (lambda s: None)
        on_file = on_file or (lambda s: None)
        images = images or []
        if not self.online:
            reply, files = (t(self.lang, "image_offline"), []) if images else self._offline(text)
            on_text(reply)
            for f in files:
                on_file(f)
            return reply

        content = [_image_block(p) for p in images] + [{"type": "text", "text": text}]
        messages = self._trim([*self.messages, {"role": "user", "content": content}])
        reply_parts: List[str] = []
        system = build_system_prompt(self.lang, self.profile)
        for round_index in range(MAX_TOOL_ROUNDS + 1):
            with self.client.messages.stream(
                    model=self.model, max_tokens=self.max_tokens, system=system,
                    tools=TOOL_SCHEMAS if round_index < MAX_TOOL_ROUNDS else [],
                    messages=messages) as stream:
                if reply_parts:
                    reply_parts.append("\n")
                    on_text("\n")
                for chunk in stream.text_stream:
                    reply_parts.append(chunk)
                    on_text(chunk)
                msg = stream.get_final_message()
            messages.append({"role": "assistant", "content": _blocks_to_params(msg.content)})
            if msg.stop_reason != "tool_use":
                self.messages = messages
                return "".join(reply_parts).strip()
            if round_index == MAX_TOOL_ROUNDS:
                break
            results = []
            for b in msg.content:
                if b.type != "tool_use":
                    continue
                out = run_tool(b.name, dict(b.input), self.profile, images=images)
                path = json.loads(out).get("saved_to")
                if path:
                    self.files.append(path)
                    on_file(path)
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
            messages.append({"role": "user", "content": results})
        raise RuntimeError("The assistant reached the tool limit. Try a shorter request.")

    # ---------------------------------------------------------------- offline
    def _offline(self, text: str):
        """Keyword-based fallback (English/Arabic/Persian): colour advice and drawings only."""
        L = self.lang
        if not self.profile:
            return t(L, "off_need_skin"), []
        g, c = style.find_garment(text), style.find_color(text)
        if not g:
            return t(L, "off_need_garment"), []
        d, u = self.profile["depth"], self.profile["undertone"]
        names = {v: k for k, v in style.PALETTE.items()}
        if not c:
            best = ", ".join(r["name"] for r in style.rank_palette(d, u, 5))
            return t(L, "off_pick", garment=g, list=best), []
        sc = style.score_color(c, d, u)
        verdict = t(L, {"excellent": "v_great", "good": "v_good", "acceptable": "v_ok", "low": "v_low"}[sc["verdict"]])
        lines = [t(L, "off_result", garment=g, color=names.get(c, c), score=sc["score"], verdict=verdict)]
        better = [r["name"] for r in style.rank_palette(d, u, 4, exclude=c) if r["score"] > sc["score"]]
        if better:
            lines.append(t(L, "off_better", list=", ".join(better)))
        path = str(style.render_garment(g, c, OUTPUT_DIR))
        self.files.append(path)
        return "\n".join(lines), [path]
