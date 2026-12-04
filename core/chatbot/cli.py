"""Interactive terminal chat."""
import argparse
import re
import sys
from pathlib import Path

from .engine import ChatEngine, DEFAULT_MODEL
from .i18n import DEFAULT_LANG, SUPPORTED_UI, is_rtl, norm_lang, t
from .tools import classify_garment_image

PHOTO_ARGUMENT = re.compile(r"""(?:"([^"]+)"|'([^']+)'|([^\s"']+))(?:\s+(.*))?""")


def _make_display(rtl_fix: bool):
    """Optional bidi/shaping for terminals that cannot render Arabic/Persian correctly."""
    if not rtl_fix:
        return lambda s, lang: s
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
    except ImportError:
        print("Install `arabic-reshaper` and `python-bidi` to use --rtl-fix.", file=sys.stderr)
        return lambda s, lang: s
    return lambda s, lang: "\n".join(get_display(arabic_reshaper.reshape(l)) for l in s.split("\n")) if is_rtl(lang) else s


def run_chat(argv=None) -> int:
    ap = argparse.ArgumentParser(description="NEXORA Assistant: multilingual chatbot (default: British English)")
    ap.add_argument("--lang", default=DEFAULT_LANG, help=f"reply language, e.g. {', '.join(SUPPORTED_UI)} or any language name")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--rtl-fix", action="store_true", help="reshape Arabic/Persian for terminals without bidi support")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        eng = ChatEngine(lang=args.lang, model=args.model)
    except ImportError:
        ap.error("Install anthropic to use the Claude API.")
    except ValueError as exc:
        ap.error(str(exc))
    show = _make_display(args.rtl_fix)

    def say(key, **kw):
        print(show(t(eng.lang, key, **kw), eng.lang))

    say("welcome")
    if not eng.online:
        say("no_key")
    pending_images = []

    while True:
        try:
            line = input(f"\n{show(t(eng.lang, 'you'), eng.lang)}> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            say("bye")
            return 0
        if not line:
            continue

        if line.startswith("/"):
            cmd, _, rest = line.partition(" ")
            cmd, rest = cmd.lower(), rest.strip()
            if cmd in ("/quit", "/exit", "/q"):
                say("bye")
                return 0
            if cmd == "/help":
                say("help")
            elif cmd == "/new":
                eng.reset()
                pending_images.clear()
                say("new_chat")
            elif cmd == "/lang":
                eng.lang = norm_lang(rest or DEFAULT_LANG)
                say("lang_set", lang=eng.lang)
            elif cmd == "/skin":
                parts = rest.split()
                try:
                    depth, undertone = parts
                    eng.set_skin(int(depth), undertone.lower())
                    say("skin_set", depth=depth, under=undertone.lower())
                except ValueError:
                    say("skin_usage")
            elif cmd in ("/image", "/classify"):
                if cmd == "/image" and not eng.online:
                    say("image_offline")
                    continue
                match = PHOTO_ARGUMENT.fullmatch(rest)
                if not match or (cmd == "/classify" and match[4]):
                    say("classify_usage" if cmd == "/classify" else "image_usage")
                    continue
                name = match[1] or match[2] or match[3]
                photo = Path(name).expanduser()
                if not photo.is_file():
                    say("image_missing", path=name)
                    continue
                if cmd == "/classify":
                    result = classify_garment_image(str(photo))
                    if "error" in result:
                        say("err_generic", err=result["error"])
                    else:
                        say("classification", label=result["predicted_condition"], confidence=result["confidence"])
                        for label, probability in result["category_probabilities"].items():
                            print(f"  {label}: {probability:.1%}")
                        if "crop_status" in result:
                            say("crop_status", label=result["crop_status"])
                    continue
                pending_images.append(str(photo.resolve()))
                if not match[4]:
                    say("image_attached")
                    continue
                line, cmd = match[4], ""
            else:
                say("help")
            if cmd:
                continue

        print(f"\n{show(t(eng.lang, 'bot'), eng.lang)}> ", end="", flush=True)
        images = pending_images.copy()
        pending_images.clear()
        files = []
        try:
            def on_text(chunk):
                if not (args.rtl_fix and is_rtl(eng.lang)):   # bidi fixing needs whole lines
                    print(chunk, end="", flush=True)

            reply = eng.ask(line, images=images, on_text=on_text, on_file=files.append)
            if args.rtl_fix and is_rtl(eng.lang):
                print(show(reply, eng.lang), end="")
            print()
        except KeyboardInterrupt:
            print("\n[interrupted]")
        except Exception as e:
            name = type(e).__name__
            key = ("err_auth" if name == "AuthenticationError" else "err_rate" if name == "RateLimitError"
                   else "err_conn" if name in ("APIConnectionError", "APITimeoutError") else None)
            print()
            print(show(t(eng.lang, key) if key else t(eng.lang, "err_generic", err=e), eng.lang))
        for path in files:
            say("saved", path=path)
