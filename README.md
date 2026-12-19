# Stage 2: Image hallucinations

This project makes 10 new images from 10 real photos. We compare the new images with the original photos. We also use an AI model to find objects and measure how much space they take in each image.

The goal is to show visual changes related to errors discussed in three research papers. We do not repeat the full experiments from these papers.

## What we mean by a hallucination

Here, a hallucination is a detail that is different from the source photo, or a clear visual error. Our prompts intentionally ask for changes. A change requested in a prompt is **not** a failure to follow that prompt. We keep these two ideas separate in the analysis.

For example, if the source shows a red jacket and the prompt asks for a purple jacket, a purple result is an intentional change. If the prompt asks for green skis and the model also makes the snow green, that extra change can be attribute leakage.

We do not claim that every planned error appears in the results. `cases.json` shows the target of each case. `ANALYSIS.md` describes what we actually see.

## What the assignment asks for

- A Scientific Python script or notebook, with clear comments.
- A known dataset, with at least two objects in each selected original image.
- Ten original images and ten images with invented details or visual errors.
- A segmentation model to measure object area in the modified images.
- The model names and versions, prompts, settings, object descriptions, and area percentages.
- A short analysis with numbers and visual observations.
- A GitHub repository containing the code and images.
- English text, work with the original partner, and submission by December 24.

The brief allows AI help. Each student still needs to understand the code, document it, run it, and present the examples. This repository records the assistant's run. It does not claim that a student has already run it. The students should add their names and confirm their own run before submission.

## What is in this repository

| File or folder | What it contains |
| --- | --- |
| `experiment.py` | Main Python program. Comments explain each block. |
| `cases.json` | The 10 source IDs, prompts, seeds, and planned error types. |
| `requirements.txt` | Python library versions used for the experiment. |
| `data/originals/` | Ten real photos from COCO 2017 validation. |
| `outputs/generated/` | Ten PNG images made by SD-Turbo. |
| `outputs/masks/` | Black-and-white object masks from Mask R-CNN. White means object. |
| `outputs/comparisons/` | For each case: original, generated image, and mask overlay. |
| `outputs/records/` | Exact prompt and generation settings for each image. |
| `outputs/object_measurements.csv` | One row for each detected object, including its area percentage. |
| `outputs/case_summary.csv` | Detection totals for each case. |
| `outputs/object_areas.png` | A chart of the largest detected object in each new image. |
| `outputs/environment.json` | Actual Python and library versions for the saved run. |
| `outputs/segmentation_settings.json` | Segmentation model identity and thresholds. |
| `ANALYSIS.md` | What changed in each example, results, and limits. |
| `visual_review.json` | Visual observations and hashes linking them to the exact reviewed images. |
| `IMAGE_CREDITS.md` | Original image links and credits. |
| `REFERENCES.md` | The papers and model documentation. |

## Models

**Image generation:** Stability AI SD-Turbo, `stabilityai/sd-turbo`, revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`. This is a distilled Stable Diffusion 2.1 model. We use its image-to-image pipeline. The original photo and a text prompt are both inputs. No manual painting or copy-and-paste editing is used to make the generated images.

**Object segmentation:** Torchvision Mask R-CNN with ResNet-50 FPN, weights `COCO_V1`. This trained model predicts separate object masks. CLIP alone is not a segmentation model, so we do not use it for pixel areas.

## How to run

Use Python 3.11. Open a terminal in this repository. First make a separate environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate it with `.venv\Scripts\activate` instead. Then run:

```bash
python experiment.py
```

The first run downloads the model weights. Allow several GB of disk space and an internet connection. CPU works, but it is slower than a GPU. No paid API key is needed for these public weights. You must follow the model and image license terms.

The program prints its progress and a small results table. It also saves every result to the folders listed above. It does not need a pop-up window.

The saved images are kept by default. To make them again, run:

```bash
python experiment.py --stage generate --force
python experiment.py --stage measure
```

If you have an NVIDIA GPU, use `--device cuda` for generation. On a compatible Apple computer, you can try `--device mps`. The saved run uses CPU. Different hardware or library versions can give slightly different results, even with the same seed.

The script updates tables, figures, and `ANALYSIS.md`. The observations come from visual review saved in `visual_review.json`. If you generate different images, review them and update the observations and their image hashes. The report step stops if a reviewed image has changed. Do not keep an old explanation for a new result.

## How the program works

1. Read the ten cases from `cases.json`.
2. Check the original photos. Download a selected photo only if it is missing.
3. Resize each photo to fit a 512 by 512 image, with gray padding where needed. This keeps its shape and does not cut off the edges.
4. Give the original photo and prompt to SD-Turbo. Use four requested steps, strength 0.75, and guidance scale 0. This gives three actual denoising steps.
5. Save the new image and the exact settings. Each case has a fixed seed.
6. Run Mask R-CNN separately on the original and generated images.
7. Keep detections with confidence at least 0.5. Turn mask probabilities of at least 0.5 into object pixels.
8. Measure object pixels and save tables, masks, and comparison figures.
9. Read the figures and write an honest explanation of what happened.

## How object area is calculated

```text
object area percent = 100 × number of object-mask pixels / number of full-image pixels
```

For example, 26,214 object pixels in a 512 by 512 image take about 10% of the full image. We count pixels inside the predicted object mask. We do not use the rectangular box as the object area.

The generated-image area includes the whole 512 by 512 canvas. The original-image area uses the original photo dimensions. Instance masks can overlap, so their percentages do not have to sum to 100%.

The model can miss an object or draw a poor mask, especially on unusual generated shapes. A missing detection does not prove that an object is missing. We inspect the images as well. These ten examples are a small demonstration, not a reliable estimate of how often the model fails.

## How to read the output

Start with `ANALYSIS.md`. Open the comparison image for each case. Then find that case in `outputs/object_measurements.csv` to see each detected object's name, confidence, mask pixels, full-image pixels, and percentage. Open `outputs/records/01.json`, for example, to see the exact generation information for case 01.

PNG, CSV, and JSON are our practical format choices. The assignment does not require one specific file format or a graphical application.
