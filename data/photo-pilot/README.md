# Real photo pilot

This pilot contains 19 photos and video frames from real captures. See [manifest.csv](manifest.csv) for sources, credits and licences. These photos informed method selection. The shipped CNN and pretrained Qwen weights were never trained on these images.

| Condition | Photos | Garment groups |
|---|---:|---:|
| Inside Out | 11 | 11 |
| Properly Displayed | 1 | 1 |
| Back Side | 1 | 1 |
| Poorly Positioned | 6 | 3 |

The three views of the Met's haori share one group. For aRTF, visually matching garments share a conservative group across locations. For ABC-130K we retained only one frame per visually distinct shirt colour, as the source has no garment identity field. Each source row identifies the original image, archive member or video frame. JPEG conversion preserves the full frame.

## Three-condition CNN baseline

- It assigned Poorly Positioned to the six selected aRTF photos. All six are from the publisher's test split and show an obstructing fold or bunching. These positive examples alone do not measure false alarms or estimate performance across aRTF.
- The framing model also reported Cropped for all six, even though the relevant defect was folding, with the garment in the frame.
- The model has no Inside Out output. It assigned Poorly Positioned to nine of the eleven inside-out examples and Back Side to two.
- The model assigned Poorly Positioned to all three haori views. This same-garment comparison exposes a failure across front, back and inside views.

See [row-level predictions](pilot_predictions.csv) and [the evaluated checkpoint hash](checkpoint-sha256.txt). These examples are a qualitative pilot and a set of known cases to retain for regression checks. An independent final evaluation needs additional garments, balanced conditions and an unused capture set.

## Four-condition judging demo

The [actual API run](../../model/orientation_pilot_evaluation.json) identified 4 of 11 Inside Out photos and all six aRTF folds. It referred all 19 photos for review. Both exterior haori views were still classified as Poorly Positioned.

## Exploratory four-class classifier

The experiment trained a class-balanced logistic classifier on frozen Fashion Vision AI features. It used the six ABC-130K photos as Inside Out examples and 160 images drawn with seed 42 from each of the three DeepFashion training classes. The five non-robot Inside Out examples and the aRTF fold examples stayed outside that fit.

The experiment detected 2 of 5 non-robot Inside Out photos. It incorrectly flagged all 6 aRTF fold photos as Inside Out. Accuracy on the original 512-photo DeepFashion test split was 85.35%, compared with 88.09% for the shipped classifier on that split. The experimental classifier is unsuitable for the demo. The [experiment report](four_class_experiment.json) lists the predictions and checkpoint hash.

## Sources

- [aRTF Clothes](https://zenodo.org/records/10875542), Thomas Lips, Victor-Louis De Gusseme and Francis wyffels, CC BY 4.0. Selected RGB originals from the publisher's test split were resized and re-encoded. The condition labels and grouping were added for this pilot. The dataset provides garment keypoints, masks and boxes.
- [ABC-130K](https://huggingface.co/datasets/xdof/ABC-130k), published with XDOF, [Apache 2.0](LICENSE-ABC-130K.txt). The selected frames were extracted from the [public LeRobot conversion](https://huggingface.co/datasets/Dario-Shit2/ABC-130k/tree/main/train/fold_the_inside_out_t_shirt__480x640). The converted release lists 475 training episodes for this task, with 27 containing a timestamped reversal label. Three frames around each marked episode were reviewed, and six pre-reversal frames with visible inner tags or seams were retained. All contain robot arms and station backgrounds. These frames provide garment-orientation evidence and have limited coverage of catalogue photography.
- [Wikimedia Commons inside-out clothing](https://commons.wikimedia.org/wiki/Category:Inside-out_clothing). The manifest credits the creator and licence of each photo individually.
- [The Metropolitan Museum of Art, Man's Formal Jacket (Haori), 1983.564](https://www.metmuseum.org/art/collection/search/45403), public domain. The object page identifies the inside-out overall view.
