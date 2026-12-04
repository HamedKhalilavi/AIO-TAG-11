"""Join DeepFashion crop annotations to local images and ZIP members."""

from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
from tarfile import TarError, open as open_tar
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy.io import loadmat

from core.config import RAW_DIR

BENCHMARKS = {
    "category": ("Category and Attribute Prediction Benchmark", "Anno_coarse/list_landmarks.txt"),
    "consumer": ("Consumer-to-shop Clothes Retrieval Benchmark", "Anno/list_landmarks_consumer2shop.txt"),
    "landmark": ("Fashion Landmark Detection Benchmark", "Anno/list_landmarks.txt"),
    "inshop": ("In-shop Clothes Retrieval Benchmark", "Anno/list_landmarks_inshop.txt"),
}
LANDMARK_COUNTS = {"1": 6, "2": 4, "3": 8}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
INSHOP_ARCHIVES = ("Anno/densepose/img_iuv.zip", "Anno/segmentation/img_highres_seg.zip")


@dataclass(frozen=True)
class CropSample:
    path: Path
    member: str | None
    label: int
    group: str


def image_key(name):
    parts = PurePosixPath(name.replace("\\", "/").casefold()).parts
    for index in range(len(parts) - 2, -1, -1):
        if parts[index] in {"img", "img_highres", "g2"}:
            return "/".join(parts[index + 1:])
    return "/".join(parts)


def read_landmarks(path):
    labels = {}
    with path.open(encoding="utf-8-sig") as file:
        header = next(file, "").strip()
        columns = next(file, "").split()
        if not header.isdecimal() or "landmark_visibility_1" not in columns:
            raise ValueError(f"Invalid landmark annotation file: {path.name}")
        for line in file:
            fields = line.split()
            count = LANDMARK_COUNTS.get(fields[1]) if len(fields) >= 2 else None
            if count is None or len(fields) - count * 3 not in (2, 3):
                continue
            visibility = fields[-count * 3::3]
            if all(value in {"0", "1", "2"} for value in visibility):
                labels[image_key(fields[0])] = int("2" in visibility)
    if not labels:
        raise ValueError(f"No usable landmark rows in {path.name}")
    return labels


def image_index(folder, extra_archives=()):
    images = {}
    warnings = []
    for directory in dict.fromkeys(folder / name for name in ("Img", "img", "img_highres")):
        if directory.is_dir():
            for path in directory.rglob("*"):
                if path.suffix.casefold() in IMAGE_EXTENSIONS and path.is_file():
                    images.setdefault(image_key(path.relative_to(folder).as_posix()), (path, None))

    archives = ("Img/img.zip", "Img/img_highres.zip", *extra_archives)
    for relative in archives:
        path = folder / relative
        if not path.is_file():
            continue
        try:
            with ZipFile(path) as archive:
                for entry in archive.infolist():
                    if PurePosixPath(entry.filename).suffix.casefold() not in IMAGE_EXTENSIONS:
                        continue
                    if entry.flag_bits & 1:
                        message = f"{path.name} requires extraction with the dataset password"
                        if message not in warnings:
                            warnings.append(message)
                    else:
                        images.setdefault(image_key(entry.filename), (path, entry.filename))
        except BadZipFile:
            warnings.append(f"{path.name} is not a valid ZIP")
    return images, warnings


def synthesis_names(folder):
    with open_tar(folder / "Img" / "subset_index.tar.gz", "r:gz") as archive:
        index = archive.extractfile("subset_index.mat")
        if index is None:
            raise ValueError("Missing subset_index.mat")
        with index:
            mat = loadmat(BytesIO(index.read()), variable_names=["nameList"], simplify_cells=True)
    return {image_key(name) for name in np.atleast_1d(mat["nameList"]).ravel()}


def matching_samples(labels, images, family):
    samples = []
    for name in labels.keys() & images.keys():
        path, member = images[name]
        garment = name.rsplit("/", 1)[0]
        samples.append((name, CropSample(path, member, labels[name], f"{family}/{garment}")))
    return dict(sorted(samples))


def collect_crop_sources(raw_dir=RAW_DIR):
    matches = {}
    inventory = {}
    category_labels = category_images = {}
    for source, (folder, annotation) in BENCHMARKS.items():
        benchmark = raw_dir / folder
        extras = INSHOP_ARCHIVES if source == "inshop" else ()
        images, warnings = image_index(benchmark, extras)
        try:
            labels = read_landmarks(benchmark / annotation)
        except (OSError, ValueError) as error:
            warnings.append(str(error))
            labels = {}
        if not images:
            warnings.append("No readable images or image archive found")
        matches[source] = matching_samples(labels, images, source)
        inventory[source] = {"benchmark": folder, "landmarks": len(labels), "warnings": warnings}
        if source == "category":
            category_labels, category_images = labels, images

    folder = "Fashion Synthesis Benchmark"
    benchmark = raw_dir / folder
    images, warnings = image_index(benchmark, ("Img/G2.zip",))
    try:
        names = synthesis_names(benchmark)
        labels = {name: category_labels[name] for name in names & category_labels.keys()}
    except (OSError, TarError, KeyError, ValueError) as error:
        warnings.append(f"Synthesis index unavailable: {error}")
        labels = {}
    if not labels:
        warnings.append("No matching Category and Attribute landmark annotations")
    matches["synthesis"] = matching_samples(labels, category_images | images, "category")
    if labels and not matches["synthesis"]:
        warnings.append("No original photos match the synthesis index")
    # Keep one copy of each photo shared by Category and Synthesis.
    synthesis_labels = Counter(sample.label for sample in matches["synthesis"].values())
    if min(synthesis_labels[0], synthesis_labels[1]) >= 5:
        for name in matches["synthesis"]:
            matches["category"].pop(name, None)
    else:
        matches["synthesis"] = {name: sample for name, sample in matches["synthesis"].items()
                                if name not in matches["category"]}
    inventory["synthesis"] = {"benchmark": folder, "landmarks": len(labels), "warnings": warnings}

    sources = {}
    for source, samples in matches.items():
        counts = Counter(sample.label for sample in samples.values())
        entry = inventory[source]
        entry.update(complete=counts[0], cropped=counts[1])
        if min(counts[0], counts[1]) >= 5:
            sources[source] = list(samples.values())
        else:
            entry["warnings"].append("Need at least five matched images per crop class")
    return sources, inventory
