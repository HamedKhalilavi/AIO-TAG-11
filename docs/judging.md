# Fashion Vision AI

## Run the judging demo

The target is iWISE AI Challenge 23, a tool for e-commerce catalogue reviewers. Extract `TAG-11-iWISE.zip` completely and run `Start-Demo.cmd` on 64-bit Windows. The launcher checks the local services, opens the demo, and keeps both services running until you press Ctrl+C in its window.

- Install 64-bit Python 3.13 with the `py.exe` launcher. The first run needs internet to install Python dependencies. The archive already contains the vision weights and binaries. Subsequent runs with the same dependencies work locally.
- The four-condition route was tested on a Windows machine with an NVIDIA RTX 4050 (6 GB). For CPU inference use `Start-Demo.cmd -Cpu`. Allow more time per photo. The local URL is [Garment photo inspection](http://127.0.0.1:8000/demo/).
- If local ports 8000 or 8186 are occupied, pass options such as `Start-Demo.cmd -Port 8010 -OrientationPort 8196`. Setup errors point to files under `logs/`.

Choose your own photo or select **Sample shirt** or **Sample inside-out jeans**, then select **Inspect photo**. Uploaded photos are transmitted only to the loopback services and are not retained by the demo. Using the three-condition CNN alone with `python -m uvicorn api:app` is supported when the Qwen runtime is unavailable.

The API puts Inside Out first when the orientation evidence score exceeds 0.65. The four displayed values are normalized model scores. They have not been independently calibrated. Human review is triggered by an unsuitable prediction, a top score below 0.80, a framing flag, an uncertain orientation or an unavailable class score. When a photo cannot be scored by the orientation service, the API reports three scores and requires review. The separate framing estimate can also produce false alarms, including on the sample shirt.

## Four-condition evaluation

| Condition | Correct | Labelled photos |
|---|---:|---:|
| Properly Displayed | 15 | 20 |
| Inside Out | 5 | 7 |
| Back Side | 18 | 20 |
| Poorly Positioned | 18 | 22 |
| **Total** | **56** | **69** |

This run used the actual `/predict` endpoint. The evaluation contained nine independently annotated source photos and 60 held-out DeepFashion photographs sampled with seed 295 and 20 per condition. None of the 62 exterior photos were called Inside Out. Both missed Inside Out photos were cropped views from a single Wikimedia photo. The project still flagged both for human review as Poorly Positioned. The small set measures performance on these images. Expected performance on the hidden iWISE test and general calibration remain unknown. [Per-photo results and confusion matrix](../model/four_condition_evaluation.json) · [External photo manifest with sources, observations and licences](orientation-evaluation-sources.csv).

The same four-condition API scored 446 of 512 (87.11%) on the full DeepFashion split, which includes the 60 DeepFashion photos above and has no Inside Out labels. It predicted Inside Out for five photos labelled Poorly Positioned. In the 19-image pilot the API identified 4 of 11 real Inside Out photos and all six obstructing folds from aRTF. The pilot contains photos inspected during method selection. [Full DeepFashion API run](../model/four_condition_deepfashion_evaluation.json) · [Pilot results](../model/orientation_pilot_evaluation.json) · [Candidate data sources](data-sources.md).

## DeepFashion CNN stress test

| Test input | Original accuracy | Current accuracy | Current macro F1 |
|---|---:|---:|---:|
| Original held-out photos | 89.65% | 88.09% | 0.8811 |
| Reduced brightness | 71.29% | 88.48% | 0.8854 |
| Increased brightness | 84.57% | 84.96% | 0.8503 |
| Tilted 8° | 33.20% | 87.89% | 0.8788 |
| Reduced resolution | 80.08% | 85.55% | 0.8555 |

Both checkpoints cover three classes. The four stress tests modify the same 512 held-out DeepFashion In-shop photos and keep their original labels. The rotation test also introduces dark corners. No garment group crosses the original training, validation and test splits.

The current model starts from the original CNN and adds four epochs of augmentation with rotation, brightness, contrast and resolution changes. The final epoch mixes border colours because black corners triggered systematic errors. The current model trades 1.56 percentage points on the original photos for materially better stress results. The known rotation failure informed the augmentation, so a separate real-photo test remains necessary. The separate crop model achieved 87% on 1,200 In-shop photos. See [the current stress report](../model/robustness_report.json), [the baseline](../model/robustness_baseline.json), [training history](../model/training_history.json) and [the crop report](../model/crop_evaluation.json).

## Labelling and further training

Use the following labelling order for photos that show more than one condition. Omit uncertain examples from the scored set and keep them for qualitative error analysis.

1. **Inside Out.** The garment is reversed and the inner surface is visible, with cues such as exposed seam allowances, inward-facing labels or pocket bags.
2. **Poorly Positioned.** The garment is not visibly reversed and a missing edge, serious fold or obstruction prevents inspection. A reversed garment with enough evidence to identify the inside belongs to Inside Out.
3. **Back Side.** The garment is complete and clear, with the back facing the camera.
4. **Properly Displayed.** The garment is complete and clear, with the front facing the camera.

Photograph several examples per garment across the four conditions and vary the backgrounds, light, angles and garment types across every class. Keep all views of each physical garment under one group ID. Use a separate capture session with different garments for the independent test. Record each source and permitted use. A manifest has columns `filepath,label,group`; relative paths resolve from the manifest directory. The accepted label IDs appear in `core/config.py`.

```powershell
python main.py --stage train --require-all-classes --real-manifest photos/train.csv --warm-start model/garment_classifier_best.pth
python main.py --stage evaluate --require-all-classes
python -m core.robustness --manifest photos/independent.csv --stress --output independent-evaluation.json
```

The strict training command requires all official labels. It groups train, validation and test by garment and enables class-preserving augmentation. Training samples balance conditions, then garments within each condition. Checkpoint selection uses validation macro F1, which gives each condition equal importance. Retain the original checkpoint and score its successor on real independent photos before using it for judging. The independent evaluator checks for repeated group IDs and exact image duplicates. Use stable IDs across manifests so all photos of a garment are detected.

For fresh team photographs, put the images under `photos/development/<garment ID>/<label>/` or `photos/holdout/<garment ID>/<label>/`. Run `python scripts/prepare_capture.py photos` to generate `photos/development.csv` and `photos/holdout.csv`. Use the first for `--real-manifest` and the second for independent evaluation. The utility checks that each collection includes all four labels, that garment IDs do not cross collections, and that no exact file is reused.

The orientation evaluation script takes one `--manifest` and `--images` directory per collection, and an `--output` JSON path. For the 69-photo run, use the source manifest and matching external photos, then `data/cleaned/real/test.csv` with `data/cleaned` as the base directory and `--sample-last-per-class 20`. The two Commons images are garment-only crops from the 1280 × 847 rendition. The jacket box is `(83, 190, 326, 435)` and the blouse box is `(802, 210, 1003, 573)`, in left, top, right, bottom order. To reproduce the CNN results after preparing the DeepFashion images, run `python -m core.robustness --stress`. To regenerate the full archive from the corresponding local assets, run `python scripts/package_submission.py --out TAG-11-iWISE.zip --runtime offline-runtime`.

## Sources and disclosure

- [iWISE AI & Web Programming Challenge](https://iwise.org/categories/itech-category/ai-web-programming-challenge/), official problem and judging criteria.
- [DeepFashion](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html), CUHK Multimedia Laboratory. The package includes split metadata and model results. Obtain the training photos from the official source under its terms.
- Demo sample photographs are [T-shirt2.jpg](https://commons.wikimedia.org/wiki/File:T-shirt2.jpg) by Elkagye (public domain) and [Women's Levi's jeans inside out](https://commons.wikimedia.org/wiki/File:Women%27s_Levi%27s_jeans_inside_out.jpg) by 1Veertje (CC BY-SA 4.0).
- [Qwen3-VL-4B-Instruct GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/1cd86afb9a95c410a6038ab3b40d8b578c892266), Q4_K_M weights and Q8_0 projector (Apache-2.0), provides orientation evidence through [llama.cpp b13145](https://github.com/ggml-org/llama.cpp/releases/tag/b13145) (MIT). No garment photos were used to fine-tune Qwen. The orientation threshold and prompt are in `core/orientation.py`.
- The other components are a PyTorch CNN trained on DeepFashion, a scikit-learn HOG/LinearSVC framing classifier and a FastAPI web demo. The optional NEXORA terminal assistant can use the Claude API when configured and sends attachments to that service. It is separate from the judging workflow.
- OpenAI Codex assisted with implementation updates, data sourcing, evaluation tooling, this documentation and the judging slides. The registered team must complete the [originality and AI disclosure](submission-declaration.md) with its actual contributions and ownership details.
