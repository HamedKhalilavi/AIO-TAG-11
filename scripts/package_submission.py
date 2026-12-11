"""Build a judging archive from the working tree without bundling training images."""

import argparse
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOTS = (
    "api.py", "chat.py", "main.py", "model.py", "README.md", "requirements.txt",
    "requirements-demo.txt", "Start-Demo.cmd", ".gitignore", "core", "demo", "scripts",
    "docs/judging.md", "docs/reproduce.md", "docs/ai-disclosure.md", "docs/data-sources.md",
    "docs/images/inspection-demo.png", "docs/orientation-evaluation-sources.csv",
    "data/cleaned/real", "data/photo-pilot", "model",
)
WEIGHTS = {"model/garment_classifier_best.pth", "model/clothing_model.pkl"}
ORIENTATION_WEIGHTS = {
    "Qwen3VL-4B-Instruct-Q4_K_M.gguf": "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a",
    "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf": "30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d",
}


def included(path):
    relative = path.relative_to(ROOT)
    if any(part.startswith(".") or part == "__pycache__" for part in relative.parts[1:]):
        return False
    if "images" in relative.parts and relative.parts[0] != "docs":
        return False
    if path.suffix.lower() in {".pth", ".pt", ".pkl"}:
        return relative.as_posix() in WEIGHTS
    return path.suffix.lower() in {
        "", ".csv", ".css", ".gif", ".html", ".ipynb", ".jpg", ".jpeg", ".js", ".json", ".md",
        ".cmd", ".pdf", ".png", ".pptx", ".ps1", ".py", ".svg", ".txt", ".webp",
    }


def add_runtime(archive, runtime):
    dest = "offline-runtime"
    for name, expected in ORIENTATION_WEIGHTS.items():
        path = runtime / name
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Incorrect SHA-256 for {path}")
        archive.write(path, f"{dest}/{name}", compress_type=ZIP_STORED)
    for name in ("LICENSE-Qwen.txt", "LICENSE-llama.cpp.txt"):
        archive.write(runtime / name, f"{dest}/{name}")
    binaries = runtime / "llama-vulkan"
    files = [binaries / name for name in ("llama-server.exe", "LICENSE-LLVM-OpenMP")]
    files.extend(sorted(binaries.glob("*.dll")))
    for path in files:
        archive.write(path, f"{dest}/llama-vulkan/{path.name}")


def package(output, runtime=None):
    output = output.resolve()
    if output.suffix.lower() != ".zip":
        raise ValueError("The judging archive must use a .zip extension.")
    with NamedTemporaryFile(dir=output.parent, suffix=".zip", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=6) as archive:
            for name in PACKAGE_ROOTS:
                root = ROOT / name
                paths = sorted(root.rglob("*")) if root.is_dir() else [root]
                for path in paths:
                    if path.is_file() and included(path):
                        archive.write(path, path.relative_to(ROOT).as_posix())
            if runtime is not None:
                add_runtime(archive, runtime)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "Fashion-Vision-AI-Source.zip")
    parser.add_argument("--runtime", type=Path, help="Include the matching GGUF weights, runtime and licenses.")
    args = parser.parse_args()
    package(args.out, args.runtime)
    print(args.out.resolve())
