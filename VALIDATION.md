# Checks for the saved run

The assistant ran generation and segmentation on this computer using the versions in `outputs/environment.json`.

- Ten original COCO photos and ten generated PNG images are present.
- All ten originals visibly contain at least two objects.
- Every generated image has an exact prompt, seed, settings, model name, and model revision.
- Source and generated file hashes match their saved records.
- There are 148 detections in the originals and 53 in the generated images at confidence 0.5 or above. These are model detections, not verified object counts.
- Every measurement was checked against its saved black-and-white mask. The pixel counts and percentages match.
- All ten comparison figures were visually inspected.
- Local image and record links in the README and analysis were checked.
- The Python file compiles, its command-line help works, and saved generation outputs pass its reuse checks.

Visual review confirms errors in count, position, requested color/material/size, object presence, shape, and negation. It does not clearly confirm every planned category. The report explains these differences.

The student pair must still run and understand the code themselves, check the observations, and add their names before submission. An assistant's run does not replace that requirement.
