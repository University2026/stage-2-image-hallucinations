# Stage 2 – Image hallucination experiment

We took 10 photos from the [COCO 2017 validation set](https://cocodataset.org/#download). Each photo has at least two types of objects in the COCO labels. We added a stop sign to each photo. The sign is a hallucination in this experiment because there is no sign in the original scene.

## How we made the images

We used an intentional editing process. A small Python program draws the same red sign and pastes it into 10 different photos. The generation tool is a rule-based compositor using Pillow 13.0.0. It uses no trained image generator.

The editing instruction for all 10 images was “Add one floating red stop sign with no pole. Keep the original scene.” The program uses a fixed rule for that instruction. It does not interpret the text. The exact position and size for every image are in [settings.json](settings.json). The sign design and GrabCut settings are in [run_experiment.py](run_experiment.py). The [CSV](results/measurements.csv) records the instruction, model or tool versions, and settings for every image.

## How we measured the sign

We gave OpenCV GrabCut 4.11.0 a box around the sign, with 5 extra pixels on each side. GrabCut separates the sign from the background inside that box. We counted the mask pixels, divided by the total number of pixels in the whole image, and multiplied by 100.

We also compared each GrabCut mask with the exact outline of the sign we drew. We report IoU, which is the overlap divided by the total area covered by either mask. An IoU of 1 means the masks match.

## Results

The sign covers **0.81% to 2.20%** of the full image. The average is **1.51%**. The average mask IoU is **0.994**. The easiest way to see the error is to compare the edited photo with the original. The sign stands out because it has no pole and often appears in an unusual place, such as the sky or a classroom.

The snow image had the lowest IoU (0.943). The light outline of the sign blends with the snow, and GrabCut missed some of it. The other masks were almost exact. We already knew the location of the sign and gave that location to GrabCut. This experiment only measures how well it separates the sign from the background when it has a box. The experiment also uses one type of added object, so it does not tell us how often a trained generator makes hallucinations on its own.

| COCO ID | Objects in the original | What was added | Sign area | Files |
| --- | --- | --- | ---: | --- |
| 785 | person, skis | A stop sign floats over the snow to the left of the skier. | 1.16% | [Original](originals/000000000785.jpg) · [Edited](generated/000000000785.png) · [Mask](masks/000000000785.png) |
| 885 | person, tennis racket | A stop sign floats over the left side of the tennis court. | 0.81% | [Original](originals/000000000885.jpg) · [Edited](generated/000000000885.png) · [Mask](masks/000000000885.png) |
| 1993 | bed, chair | A stop sign floats against the wall above the bed. | 1.51% | [Original](originals/000000001993.jpg) · [Edited](generated/000000001993.png) · [Mask](masks/000000001993.png) |
| 7281 | person, horse | A stop sign appears in the sky beside the riders. | 1.07% | [Original](originals/000000007281.jpg) · [Edited](generated/000000007281.png) · [Mask](masks/000000007281.png) |
| 7574 | refrigerator, microwave, bottle | A stop sign appears over a kitchen cabinet. | 1.93% | [Original](originals/000000007574.jpg) · [Edited](generated/000000007574.png) · [Mask](masks/000000007574.png) |
| 7991 | carrot, knife | A stop sign floats to the left of the plate of food. | 1.30% | [Original](originals/000000007991.jpg) · [Edited](generated/000000007991.png) · [Mask](masks/000000007991.png) |
| 11149 | bicycle, motorcycle | A stop sign appears on the pavement in front of the bikes. | 1.99% | [Original](originals/000000011149.jpg) · [Edited](generated/000000011149.png) · [Mask](masks/000000011149.png) |
| 13348 | airplane, person, truck | A stop sign floats in the sky above the airplane. | 1.43% | [Original](originals/000000013348.jpg) · [Edited](generated/000000013348.png) · [Mask](masks/000000013348.png) |
| 14439 | person, kite, chair | A stop sign appears on the grass below the kite flyers. | 2.20% | [Original](originals/000000014439.jpg) · [Edited](generated/000000014439.png) · [Mask](masks/000000014439.png) |
| 17182 | book, chair | A stop sign appears on the classroom blackboard. | 1.68% | [Original](originals/000000017182.jpg) · [Edited](generated/000000017182.png) · [Mask](masks/000000017182.png) |

[All examples side by side](results/examples.jpg) · [Area chart](results/sign-area.png) · [Image credits](IMAGE_CREDITS.md)

## How to run it

Use Python 3.11 or 3.12. Open a terminal in this folder and run:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_experiment.py
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` for the activation step. The original images are already included. The script writes the edited images, the black-and-white masks, the CSV, and the chart. Open the CSV and check an original photo next to its edited version and its mask.
