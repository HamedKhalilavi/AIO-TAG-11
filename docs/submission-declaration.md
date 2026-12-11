# Originality and AI use disclosure

- **Project** — Fashion Vision AI, iWISE AI & Web Programming Challenge 23
- **Registered team and institution** — [Complete before submission]
- **Participant contributions** — [List each participant and the design, coding, annotation, training, testing or presentation they personally completed.]

The project combines a garment-condition CNN trained on DeepFashion In-shop, a separate HOG/LinearSVC framing classifier and Qwen3-VL-4B-Instruct running locally through llama.cpp. Qwen examines garment construction cues for Inside Out and was used as a pretrained model. The project applies its own combination and review rules. The optional NEXORA terminal assistant can use the Claude API when configured and is outside the live judging demo.

OpenAI Codex assisted with prototype and demo code changes, data sourcing, the orientation integration, evaluation and reproducibility tooling, documentation and judging slides. The participant contributions above identify the parts completed directly by the registered team.

The four-condition evaluation used real labelled photographs and recorded the actual API outputs. It measured 56 correct predictions across 69 photos, including 5 of 7 Inside Out examples. Both Inside Out misses were routed to review as Poorly Positioned. The full DeepFashion exterior set included 512 photos, of which five were called Inside Out. The independent Inside Out set was small and the displayed scores have not been independently calibrated.

Dataset credits, runtime versions and sources appear in the [judging guide](judging.md), [external evaluation manifest](orientation-evaluation-sources.csv) and [pilot manifest](../data/photo-pilot/manifest.csv). The registered team should review the submission against the [iWISE AI and originality requirements](https://iwise.org/categories/itech-category/ai-web-programming-challenge/) and complete the participant fields before upload.
