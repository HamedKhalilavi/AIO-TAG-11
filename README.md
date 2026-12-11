# Fashion Vision AI

Fashion Vision AI helps e-commerce catalogue reviewers check garment photos before publication. Upload a photo to see the predicted condition, scores for all four conditions, a framing estimate and any reasons for human review.

The project addresses [iWISE AI & Web Programming Challenge 23](https://iwise.org/categories/itech-category/ai-web-programming-challenge/).

## Run the demo

1. Install 64-bit Python 3.13 for Windows with the Python launcher.
2. Extract `Fashion-Vision-AI-Windows.zip` and double-click `Start-Demo.cmd`. The first run uses the internet to install Python dependencies. The archive contains the model weights and inference runtime.
3. Use **Sample inside-out jeans**, **Sample shirt** or a JPG, PNG or WebP of your own. Select **Inspect photo**.

The browser opens [the local demo](http://127.0.0.1:8000/demo/). For CPU mode, run `.\Start-Demo.cmd -Cpu` from PowerShell in the extracted folder. Uploaded photos are processed on the same computer. [Setup details and troubleshooting](docs/judging.md#run-the-demo)

![A real sample photo classified as Inside Out and flagged for human review](docs/images/inspection-demo.png)

## What it checks

| Condition | Definition |
|---|---|
| Properly Displayed | The front is visible and the garment can be inspected. |
| Inside Out | The garment is reversed and exposes features such as inner seams or pocket bags. |
| Back Side | The complete back faces the camera. |
| Poorly Positioned | Framing, folding or obstruction makes inspection difficult. |

A PyTorch CNN classifies front, back and poor positioning. A local Qwen3-VL model checks for exposed garment interiors. The prediction service combines those outputs, estimates framing with a separate HOG/LinearSVC classifier, and flags unsuitable or uncertain cases. The FastAPI service provides the same predictions to the web interface and the `/predict` endpoint.

## Evaluation

The four-condition API classified **56 of 69 real photos correctly**, including **5 of 7 Inside Out photos**. Both missed Inside Out cases went to human review. On the full 512-photo DeepFashion split, the API classified 446 photos correctly and called five exterior photos Inside Out. That split contains 60 of the 69 photos in the first test. The Inside Out test is small and the displayed scores have not been independently calibrated. [Evaluation methods, results and limitations](docs/judging.md#four-condition-evaluation)

## Technical documentation

- [Demo, model decisions, evaluation and data credits](docs/judging.md)
- [Training and evaluation commands](docs/reproduce.md)
- [AI use disclosure](docs/ai-disclosure.md)
