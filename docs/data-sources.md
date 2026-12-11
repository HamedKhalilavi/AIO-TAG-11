# Dataset review for the four garment conditions

The iWISE challenge distinguishes deliberate reversal of the garment from an exterior view of its back. Camera angle and clothing category cannot establish an inside-out label. [Official challenge](https://iwise.org/categories/itech-category/ai-web-programming-challenge/)

| Source | Where it helps | Inside Out evidence |
|---|---|---|
| [aRTF Clothes / Zenodo](https://zenodo.org/records/10875542) | Real folds and awkward presentation in household settings. Twenty original RGB images were reviewed, and six clear examples from the publisher's test split went into the pilot. CC BY 4.0. | No class in the published schema. No confirmed positive in the 20 reviewed images. |
| [Fashion-MNIST](https://www.tensorflow.org/datasets/catalog/fashion_mnist) | Low-resolution grayscale apparel category benchmark. | Its ten labels identify apparel categories. The 28 × 28 input provides limited detail for lining and seams. |
| [Fashion-1K](https://huggingface.co/datasets/Humanbased-AI/Fashion-1K) | Potential catalogue-style front examples after image and provenance review. | Its published schema contains an image field. The card does not provide orientation or an inside-out label. |
| [DeepFashion](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html), [In-shop](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/InShopRetrieval.html), and the [linked Google Drive](https://drive.google.com/drive/folders/0B7EVK8r0v71pQ2FuZ0k0QnhBQnc?resourcekey=0-NWldFxSChFuCpK4nzAIGsg) | The current training source. In-shop groups product views and supports exterior front/back and landmark-derived crop labels. The Drive opens the DeepFashion collection. | The published dataset has no Inside Out condition. An early Keras CSV listed 77 Inside Out rows with `source_type=real_photo` and no matching image files. That CSV is available in Git history. |
| [DeepFashion Landmark Detection](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/LandmarkDetection.html) | Landmark visibility, zoom and pose variation help locate potential framing examples. | Landmark visibility cannot establish exposure of the inside surface. |
| [DeepFashion2](https://github.com/switchablenorms/DeepFashion2) | `occlusion` and `zoom_in` can surface candidates for review. `pair_id` and style can group related garments. | Its viewpoint code merges side and back. The annotations do not contain a reversal label. |
| [Fashionpedia](https://fashionpedia.github.io/home/) and the [Hugging Face copy](https://huggingface.co/datasets/sandrocaseiro/fashionpedia) | Segmentation, clothing parts and attributes can help screen framing examples. | The published purpose is garment segmentation and attributes. An inside-out label was not found in the published data description. |
| [MVC](https://github.com/MVC-Datasets/MVC) | Grouped exterior front, back, left and right views can support distinct Back Side examples. Verify access for any candidate photo. | The published view definitions are exterior camera views. |
| [MV-Fashion](https://huggingface.co/datasets/MV-Fashion/MV-Fashion) | Multi-camera views for virtual try-on and fit. Access needs approval and an institutional agreement. | No inside-out annotation was found in the public documentation. |
| [OmniView](https://huggingface.co/datasets/zwpro/OmniView) | Front/back flat garment pairs are potentially useful for side discrimination. Access is gated. Its pseudo try-on material belongs outside a real-photo evaluation. | The documented garment pairs are exterior front/back. |

## Verified inside-out photographs

The [photo pilot](../data/photo-pilot/README.md) includes five real inside-out garments from Wikimedia Commons and the Met and six visually distinct T-shirts from real ABC-130K video. It has two exterior controls of the same Met garment and six aRTF examples of obstructing folds. Use the manifest's garment grouping to keep matching views together. This selected set is intended for diagnostics.

[ABC-130K](https://huggingface.co/datasets/xdof/ABC-130k) publishes a task named `fold_the_inside_out_t_shirt`. The converted release includes timestamped actions in a subset of the recordings, so candidates can be sought before the reversal and checked for exposed seams or tags. The task label alone does not determine the condition of an individual frame.

[ClothingTwin](https://diglib.eg.org/items/620dac4b-eb3f-4fe1-adee-eacaec0c0632) documents real matched inside/outside captures. The public original bundle checked contained the paper PDF. An openly downloadable corpus of its original captures was not located.
