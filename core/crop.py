"""Train and run the HOG/LinearSVC garment crop classifier."""

import json
from contextlib import ExitStack
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import joblib
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from core.config import CROP_METRICS_PATH, CROP_MODEL_PATH, CROP_SAMPLES_PER_CLASS, IMAGE_SIZE, RANDOM_SEED
from core.crop_data import collect_crop_sources

CROP_CLASSES = ("complete", "cropped")


def extract_features(image):
    image = ImageOps.pad(ImageOps.exif_transpose(image).convert("L"), IMAGE_SIZE,
                         method=Image.Resampling.LANCZOS, color=0)
    return hog(np.asarray(image, dtype=np.float32), orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys")


def predict_crop(model, image):
    return CROP_CLASSES[int(model.predict(extract_features(image).reshape(1, -1))[0])]


def prepare_features(sources, samples_per_class):
    features, labels, groups, names = [], [], [], []
    generator = Random(RANDOM_SEED)
    for source, samples in sources.items():
        if not samples:
            continue
        source_features = []
        with ExitStack() as stack:
            archives = {}
            for label in range(len(CROP_CLASSES)):
                candidates = [sample for sample in samples if sample.label == label]
                generator.shuffle(candidates)
                count = 0
                for sample in candidates:
                    path, member = sample.path, sample.member
                    try:
                        if member is not None and path not in archives:
                            archives[path] = stack.enter_context(ZipFile(path))
                        stream = archives[path].open(member) if member is not None else path.open("rb")
                        with stream, Image.open(stream) as image:
                            feature = extract_features(image)
                    except (OSError, ValueError, BadZipFile) as error:
                        print(f"Unreadable {source} photo {member or path}: {error}", flush=True)
                        continue
                    source_features.append((feature, label, sample.group))
                    count += 1
                    if count == samples_per_class:
                        break
                print(f"{source} / {CROP_CLASSES[label]}: {count} readable photos", flush=True)
        label_counts = [sum(label == index for _, label, _ in source_features) for index in range(len(CROP_CLASSES))]
        balanced_count = min(label_counts)
        if balanced_count < 5:
            print(f"Skipping {source}: need at least five readable photos per class.", flush=True)
            continue
        for label in range(len(CROP_CLASSES)):
            rows = [(feature, group) for feature, value, group in source_features if value == label]
            for feature, group in rows[:balanced_count]:
                features.append(feature)
                groups.append(group)
                labels.append(label)
                names.append(source)
    return tuple(np.asarray(values) for values in (features, labels, groups, names))


def test_metrics(expected, predictions):
    return {
        "test_count": len(expected),
        "test_accuracy": accuracy_score(expected, predictions),
        "f1_macro": f1_score(expected, predictions, labels=[0, 1], average="macro", zero_division=0),
        "per_class": classification_report(expected, predictions, labels=[0, 1], target_names=CROP_CLASSES,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(expected, predictions, labels=[0, 1]).tolist(),
    }


def write_atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train_crop(sources, inventory, samples_per_class=CROP_SAMPLES_PER_CLASS, *, require_all=False):
    if samples_per_class < 5:
        raise ValueError("Use at least five photos per crop class.")
    if not sources or (require_all and sources.keys() != inventory.keys()):
        raise ValueError("Crop data is incomplete. See the benchmark inventory above.")
    features, labels, groups, names = prepare_features(sources, samples_per_class)
    present = set(names)
    if not present or (require_all and present != sources.keys()):
        raise ValueError("Could not read enough real photos for the requested crop benchmarks.")

    strata = np.char.add(np.char.add(names, ":"), labels.astype(str))
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    for train, test in splitter.split(features, strata, groups):
        if set(strata[train]) == set(strata[test]) == set(strata):
            break
    else:
        raise ValueError("Could not split crop photos by garment with both classes in each benchmark.")

    pipeline = Pipeline([("scaler", StandardScaler()), ("svm", LinearSVC(max_iter=10000, random_state=RANDOM_SEED))])
    search = GridSearchCV(
        pipeline, {"svm__C": [0.01, 0.1, 1.0, 10.0], "svm__class_weight": [None, "balanced"]},
        cv=StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED),
        scoring="f1_macro", n_jobs=1, error_score="raise", verbose=1,
    )
    print(f"Training crop classifier on {len(train)} photos and testing on {len(test)} held-out photos.", flush=True)
    search.fit(features[train], labels[train], groups=groups[train])
    predictions = search.predict(features[test])
    report = test_metrics(labels[test], predictions)
    report.update(train_count=len(train), best_params=search.best_params_, validation_f1=search.best_score_,
                  inventory=inventory, benchmarks={})
    for name in sorted(present):
        mask = names[test] == name
        report["benchmarks"][name] = test_metrics(labels[test][mask], predictions[mask])
    write_atomic(CROP_MODEL_PATH, lambda path: joblib.dump(search.best_estimator_, path, compress=3))
    write_atomic(CROP_METRICS_PATH, lambda path: path.write_text(json.dumps(report, indent=2), encoding="utf-8"))
    print(f"Crop test accuracy: {report['test_accuracy']:.2%} | Macro F1: {report['f1_macro']:.3f}")
    print(f"Crop checkpoint: {CROP_MODEL_PATH}\nCrop evaluation: {CROP_METRICS_PATH}")
    return report


def run_crop(action, *, image_path=None, samples_per_class=CROP_SAMPLES_PER_CLASS, require_all=False, optional=False):
    if action == "predict":
        if not CROP_MODEL_PATH.is_file():
            raise FileNotFoundError("Train the crop classifier first with `python main.py --stage crop`.")
        with Image.open(image_path) as image:
            print(json.dumps({"crop_status": predict_crop(joblib.load(CROP_MODEL_PATH), image)}))
        return 0

    sources, inventory = collect_crop_sources()
    for name, info in inventory.items():
        status = "available" if name in sources else "unavailable"
        print(f"{info['benchmark']}: {status}, {info['complete']:,} complete, {info['cropped']:,} cropped", flush=True)
        for warning in info["warnings"]:
            print(f"  {warning}", flush=True)
    complete = sources.keys() == inventory.keys()
    if action == "check":
        return int(not sources or (require_all and not complete))
    if optional and not sources and not require_all:
        print("Crop training skipped because no benchmark has usable labels and images.")
        return 0
    train_crop(sources, inventory, samples_per_class, require_all=require_all)
    return 0
