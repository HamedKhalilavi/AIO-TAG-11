# Training and evaluation

The Windows demo uses the supplied checkpoints. Training and independent evaluation require the source photos.

## Set up the training environment

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

In the commands below, use Python from that environment. Obtain DeepFashion under the publisher's terms. For the In-shop CNN pipeline, place `img_iuv.zip` under `data/raw/In-shop Clothes Retrieval Benchmark/Anno/densepose/` and `list_landmarks_inshop.txt` under `Anno/` in that benchmark folder. Photos are prepared under `data/cleaned/real/images/`. Manifest paths resolve from `data/cleaned/`. [DeepFashion](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html)

```powershell
python main.py --stage download
python main.py --stage preprocess
python main.py --stage train
python main.py --stage evaluate
python -m core.robustness --stress
```

Training writes new checkpoints under `model/`. To score the included checkpoint, run preprocessing and evaluation without the training stage. The CNN uses garment-grouped splits. The separate framing classifier checks landmarks from the available DeepFashion benchmarks.

```powershell
python main.py --stage crop --action check --require-all-datasets
python main.py --stage crop
python model.py --action predict --image "path/to/photo.jpg"
```

## Reproduce the four-condition API evaluation

Start the Windows demo and put the nine external test images listed in the [source manifest](orientation-evaluation-sources.csv) under `evaluation/external/`. The two Commons images use the 1280 × 847 rendition. The jacket box is `(83, 190, 326, 435)` and the blouse box is `(802, 210, 1003, 573)`, in left, top, right, bottom order.

```powershell
python scripts/evaluate_demo.py --manifest docs/orientation-evaluation-sources.csv --images evaluation/external --manifest data/cleaned/real/test.csv --images data/cleaned --sample-last-per-class 20 --output evaluation-69.json
```

Repeat with `data/cleaned/real/test.csv` alone and omit `--sample-last-per-class` for the full DeepFashion split. Use `data/photo-pilot/manifest.csv` with `data/photo-pilot` as the image directory for the separately reported pilot.

## Train the CNN with all four labels

The [labelling protocol](judging.md#labelling-protocol) gives the condition definitions. Put new photos under `photos/development/<garment ID>/<label>/` and `photos/holdout/<garment ID>/<label>/`. The capture utility verifies that both collections contain all four labels, garment IDs are disjoint, and no identical file appears twice. The strict training command balances conditions and garment groups and selects checkpoints by validation macro F1.

```powershell
python scripts/prepare_capture.py photos
python main.py --stage train --require-all-classes --real-manifest photos/development.csv --warm-start model/garment_classifier_best.pth
python main.py --stage evaluate --require-all-classes
python -m core.robustness --manifest photos/holdout.csv --stress --output independent-evaluation.json
```

## Additional entry points

- `python -m uvicorn api:app --host 127.0.0.1 --port 8000` starts the API with the three-condition CNN and the framing classifier. The four-condition Windows launcher also starts the orientation service.
- `python chat.py --lang fa` starts the optional NEXORA terminal assistant. Its `/classify` command uses local garment inference. Online chat requires an Anthropic API key and follows the [AI use disclosure](ai-disclosure.md).
