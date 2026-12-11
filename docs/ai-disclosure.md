# AI use disclosure

| Tool or model | Role |
|---|---|
| GarmentConditionCNN | A PyTorch CNN trained on DeepFashion In-shop for three garment conditions. |
| Qwen3-VL-4B-Instruct | A pretrained vision-language model used locally through llama.cpp to examine garment construction cues for Inside Out. The project uses the published weights without fine-tuning. |
| HOG and LinearSVC | A scikit-learn framing classifier trained with labels derived from DeepFashion landmarks. |
| OpenAI Codex | Assisted with code changes to the demo, data-source review, the orientation integration, evaluation and reproducibility tooling, and technical documentation. |
| Anthropic Claude API | Optional backend for the NEXORA terminal assistant. It is used only when configured and is outside the browser demo. Attachments provided to the online assistant are sent to the Claude API. |

The four-condition evaluation uses annotated photographs and records the actual API outputs. The independent Inside Out sample is small, and the displayed scores have not been independently calibrated. [Evaluation results and limitations](judging.md#four-condition-evaluation)

The registered participants provide their individual contributions in the originality declaration submitted to iWISE. [iWISE AI and originality requirements](https://iwise.org/categories/itech-category/ai-web-programming-challenge/)
