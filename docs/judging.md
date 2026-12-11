# Fashion Vision AI technical report

## Run the demo

Extract `Fashion-Vision-AI-Windows.zip` and run `Start-Demo.cmd` on 64-bit Windows. The launcher checks the local services, opens the demo and keeps them running until you press Ctrl+C in its window.

- Install 64-bit Python 3.13 with the `py.exe` launcher. The first run needs internet to install Python dependencies. The archive already contains the vision weights and binaries. Subsequent runs with the same dependencies work locally.
- The four-condition route was tested on a Windows machine with an NVIDIA RTX 4050 (6 GB). For CPU inference use `Start-Demo.cmd -Cpu`. Allow more time per photo. The local URL is [Garment photo inspection](http://127.0.0.1:8000/demo/).
- If local ports 8000 or 8186 are occupied, pass options such as `Start-Demo.cmd -Port 8010 -OrientationPort 8196`. Setup errors point to files under `logs/`.

Choose your own photo or select **Sample shirt** or **Sample inside-out jeans**, then select **Inspect photo**. The browser sends the photo to the API on the same computer. The demo does not retain uploaded photos. The separate source archive contains code, checkpoints for the CNN and framing model, split metadata and evaluation reports.

## How predictions are made

The FastAPI application accepts JPG, PNG and WebP files up to 10 MiB and 25 megapixels. The PyTorch CNN takes a 128 × 128 view and estimates front, back and poor positioning. Qwen3-VL evaluates visible garment construction in a larger view. A separate scikit-learn HOG/LinearSVC model estimates whether the frame captures the complete garment.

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

## Labelling protocol

Use the following labelling order for photos that show more than one condition. Omit uncertain examples from the scored set and keep them for qualitative error analysis.

1. **Inside Out.** The garment is reversed and the inner surface is visible, with cues such as exposed seam allowances, inward-facing labels or pocket bags.
2. **Poorly Positioned.** The garment is not visibly reversed and a missing edge, serious fold or obstruction prevents inspection. A reversed garment with enough evidence to identify the inside belongs to Inside Out.
3. **Back Side.** The garment is complete and clear, with the back facing the camera.
4. **Properly Displayed.** The garment is complete and clear, with the front facing the camera.

The DeepFashion labels for Poorly Positioned are derived from landmarks outside the frame. The aRTF fold examples were annotated separately. Photos of the same garment stay in the same split. [Training and evaluation commands](reproduce.md)

## Sources and disclosure

- [iWISE AI & Web Programming Challenge](https://iwise.org/categories/itech-category/ai-web-programming-challenge/), official problem and judging criteria.
- [DeepFashion](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html), CUHK Multimedia Laboratory. The package includes split metadata and model results. Obtain the training photos from the official source under its terms.
- Demo sample photographs are [T-shirt2.jpg](https://commons.wikimedia.org/wiki/File:T-shirt2.jpg) by Elkagye (public domain) and [Women's Levi's jeans inside out](https://commons.wikimedia.org/wiki/File:Women%27s_Levi%27s_jeans_inside_out.jpg) by 1Veertje (CC BY-SA 4.0).
- [Qwen3-VL-4B-Instruct GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/1cd86afb9a95c410a6038ab3b40d8b578c892266), Q4_K_M weights and Q8_0 projector (Apache-2.0), provides orientation evidence through [llama.cpp b13145](https://github.com/ggml-org/llama.cpp/releases/tag/b13145) (MIT). No garment photos were used to fine-tune Qwen. The orientation threshold and prompt are in `core/orientation.py`.
- The [AI use disclosure](ai-disclosure.md) lists the tools used in the project and the scope of the reported results.
