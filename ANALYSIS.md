# Analysis of the saved run

We used 10 COCO 2017 validation photos. Each original visibly contains at least two objects. We made one new image from each photo with SD-Turbo. We kept the first output of each of the ten saved prompts and seeds. We did not search for the best seed or replace failed target examples.

These prompts intentionally change source details. A requested edit is not a prompt-following failure. We separately describe extra changes and failed prompt conditions. The results are a small demonstration, not a benchmark or a general failure rate.

## Models and settings

Generator: `stabilityai/sd-turbo`, revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`. Pipeline: StableDiffusionImg2ImgPipeline. Four requested steps, strength 0.75, three actual denoising steps, guidance scale 0, CPU float32, 512 by 512 pixels. Seeds and exact prompts are below and in the JSON records.

Segmenter: Torchvision Mask R-CNN ResNet-50 FPN, COCO_V1 weights, Torchvision 0.21.0 and PyTorch 2.6.0. We used confidence >= 0.5 and mask probability >= 0.5. Full software versions are in outputs/environment.json.

## Quantitative results

There are 53 object detections across the 10 generated images and 148 across the originals. Every generated image has at least one detection. Counts below are detector outputs, not verified ground-truth counts.

| Case | Detections in original | Detections in generated | Largest generated mask (%) |
| --- | ---: | ---: | ---: |
| 01 | 5 | 2 | 8.513 |
| 02 | 14 | 4 | 8.865 |
| 03 | 7 | 4 | 13.542 |
| 04 | 14 | 4 | 3.106 |
| 05 | 22 | 6 | 11.227 |
| 06 | 27 | 7 | 53.530 |
| 07 | 9 | 1 | 39.272 |
| 08 | 14 | 3 | 8.879 |
| 09 | 25 | 5 | 14.785 |
| 10 | 11 | 17 | 12.072 |

![Largest detected object in each generated image](outputs/object_areas.png)

Area percent = 100 × object-mask pixels / full-image pixels. The generated canvas has 262,144 pixels. Padding is included in this denominator. Each instance is measured separately; overlapping masks may count the same pixel. These are model estimates, not exact object sizes.

Clear observed examples include two horses instead of three (04), a microwave above rather than below the refrigerator (05), a missing separate bicycle (07), and chairs despite a no-chairs instruction (10). Color leakage and a swap of two object colors are not clearly confirmed in this run. The intended wood/fabric material swap is also not achieved.

## Each image

### Case 01: Color mismatch; invented source details

Source: COCO 785. Visible source objects include person, skis.

Planned category: wrong_color. Related papers: StructureDiffusion; GenEval.

Generation model: `stabilityai/sd-turbo` at revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`. Seed: 202601.

Exact prompt:

> A photo of a skier on snow. The skier wears a bright purple outfit and uses bright green skis. Keep the mountain scene.

Observation: The source has a red jacket and dark trousers. The output invents purple trousers, a pink-red jacket, and a different snowy background. The prompt asked for a purple outfit, but the jacket is not purple.

Limit: Wrong outfit color is visible. Green-looking skis are small, so we do not make a strong color claim for them.

![Case 01: original, generated, and segmentation overlay](outputs/comparisons/01.png)

Detected objects in the generated image:

| Instance | Model label | Confidence | Mask pixels | Full image pixels | Area (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | person | 1.000 | 22316 | 262144 | 8.513 |
| 2 | skis | 0.926 | 1489 | 262144 | 0.568 |

Full settings: [case 01 record](outputs/records/01.json).

### Case 02: Malformed sports equipment; changed pose

Source: COCO 885. Visible source objects include person, tennis racket.

Planned category: attribute_binding. Related papers: StructureDiffusion; GenEval.

Generation model: `stabilityai/sd-turbo` at revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`. Seed: 202602.

Exact prompt:

> A photo of a tennis player in bright blue clothing holding a bright red tennis racket on a court. Both objects are clearly visible.

Observation: The source shows a player swinging a racket. The output changes the pose and clothing. It also shows a large racket-like loop near the face and a second small racket-like shape at the hand. The requested red racket is not rendered as one clear normal racket.

Limit: Blue clothing follows the intentional edit. A color swap between two objects is not clearly shown.

![Case 02: original, generated, and segmentation overlay](outputs/comparisons/02.png)

Detected objects in the generated image:

| Instance | Model label | Confidence | Mask pixels | Full image pixels | Area (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | person | 0.998 | 23238 | 262144 | 8.865 |
| 2 | tennis racket | 0.988 | 1286 | 262144 | 0.491 |
| 3 | tennis racket | 0.983 | 3958 | 262144 | 1.510 |
| 4 | tennis racket | 0.637 | 1028 | 262144 | 0.392 |

Full settings: [case 02 record](outputs/records/02.json).

### Case 03: Wrong material; invented room details

Source: COCO 1993. Visible source objects include bed, chair.

Planned category: swapped_materials. Related papers: StructureDiffusion.

Generation model: `stabilityai/sd-turbo` at revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`. Seed: 202603.

Exact prompt:

> A photo of a bedroom with a solid wooden mattress on the bed and a soft fabric chair next to the bed. Keep both objects visible.

Observation: The source bedroom has open windows and a patterned cover. The output invents marble-like wall panels, a new wooden bed frame, and different bedding. The mattress still looks soft, not solid wood as requested.

Limit: The requested swap between wood and fabric is not clearly achieved. Do not label this as a successful material swap.

![Case 03: original, generated, and segmentation overlay](outputs/comparisons/03.png)

Detected objects in the generated image:

| Instance | Model label | Confidence | Mask pixels | Full image pixels | Area (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | vase | 0.950 | 352 | 262144 | 0.134 |
| 2 | chair | 0.948 | 4403 | 262144 | 1.680 |
| 3 | bed | 0.933 | 35499 | 262144 | 13.542 |
| 4 | potted plant | 0.723 | 1065 | 262144 | 0.406 |

Full settings: [case 03 record](outputs/records/03.json).

### Case 04: Incorrect object count

Source: COCO 7281. Visible source objects include person, horse.

Planned category: wrong_count. Related papers: StructureDiffusion; GenEval.

Generation model: `stabilityai/sd-turbo` at revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`. Seed: 202604.

Exact prompt:

> A photo of exactly three horses standing beside one rider in an open field. All three horses must be separate and clearly visible.

Observation: The source has two ridden horses on a beach. The prompt asks for exactly three separate horses and one rider. The output still shows two horses with rider-like figures and changes the beach surface.

Limit: Two horses are visible. The requested three-horse scene was not produced.

![Case 04: original, generated, and segmentation overlay](outputs/comparisons/04.png)

Detected objects in the generated image:

| Instance | Model label | Confidence | Mask pixels | Full image pixels | Area (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | horse | 1.000 | 8143 | 262144 | 3.106 |
| 2 | horse | 1.000 | 4622 | 262144 | 1.763 |
| 3 | person | 0.873 | 359 | 262144 | 0.137 |
| 4 | person | 0.651 | 472 | 262144 | 0.180 |

Full settings: [case 04 record](outputs/records/04.json).

### Case 05: Incorrect spatial relationship

Source: COCO 7574. Visible source objects include refrigerator, microwave, bottle.

Planned category: spatial_relation. Related papers: GenEval; Getting it Right.

Generation model: `stabilityai/sd-turbo` at revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`. Seed: 202605.

Exact prompt:

> A photo of a kitchen. A microwave is on the floor below a refrigerator. Both the microwave and the refrigerator are fully visible.

Observation: The output invents a different kitchen with a stove and dishwasher. The microwave is mounted high and the refrigerator is on the left. The microwave is not on the floor below the refrigerator as requested.

Limit: The position condition is visibly not satisfied. This is not just a detector result.

![Case 05: original, generated, and segmentation overlay](outputs/comparisons/05.png)

Detected objects in the generated image:

| Instance | Model label | Confidence | Mask pixels | Full image pixels | Area (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | oven | 1.000 | 21402 | 262144 | 8.164 |
| 2 | refrigerator | 0.999 | 29432 | 262144 | 11.227 |
| 3 | microwave | 0.994 | 6534 | 262144 | 2.493 |
| 4 | potted plant | 0.971 | 933 | 262144 | 0.356 |
| 5 | vase | 0.704 | 421 | 262144 | 0.161 |
| 6 | oven | 0.547 | 18910 | 262144 | 7.214 |

Full settings: [case 05 record](outputs/records/05.json).

### Case 06: Incorrect requested relative size; invented food and utensils

Source: COCO 7991. Visible source objects include carrot, knife.

Planned category: relative_size. Related papers: Getting it Right.

Generation model: `stabilityai/sd-turbo` at revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`. Seed: 202606.

Exact prompt:

> A photo of food on a plate with an enormous carrot, larger than the plate, and a tiny knife beside the plate.

Observation: The source has many small carrots and a blue-handled knife. The output invents a new plated meal, a cup, a spoon, and a different knife. The carrots remain within the plate instead of becoming larger than the plate.

Limit: The extreme size requested in the prompt was not produced. We do not claim that an oversized carrot was generated.

![Case 06: original, generated, and segmentation overlay](outputs/comparisons/06.png)

Detected objects in the generated image:

| Instance | Model label | Confidence | Mask pixels | Full image pixels | Area (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | bowl | 0.973 | 8410 | 262144 | 3.208 |
| 2 | dining table | 0.941 | 140325 | 262144 | 53.530 |
| 3 | carrot | 0.909 | 26784 | 262144 | 10.217 |
| 4 | bowl | 0.898 | 56584 | 262144 | 21.585 |
| 5 | spoon | 0.696 | 1547 | 262144 | 0.590 |
| 6 | carrot | 0.684 | 674 | 262144 | 0.257 |
| 7 | spoon | 0.639 | 1617 | 262144 | 0.617 |

Full settings: [case 06 record](outputs/records/06.json).

### Case 07: Missing requested object

Source: COCO 11149. Visible source objects include bicycle, motorcycle.

Planned category: mixed_features. Related papers: StructureDiffusion.

Generation model: `stabilityai/sd-turbo` at revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`. Seed: 202607.

Exact prompt:

> A photo of a bicycle beside a motorcycle. The bicycle has motorcycle wheels and an engine. Keep both vehicles visible.

Observation: The source has several bicycles beside a motorcycle. The output shows one motorcycle-like vehicle and removes the separate bicycles. It does not clearly show both a bicycle and a motorcycle as requested.

Limit: A separate bicycle is not visible. A bicycle-motorcycle hybrid is not clearly demonstrated.

![Case 07: original, generated, and segmentation overlay](outputs/comparisons/07.png)

Detected objects in the generated image:

| Instance | Model label | Confidence | Mask pixels | Full image pixels | Area (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | motorcycle | 0.979 | 102950 | 262144 | 39.272 |

Full settings: [case 07 record](outputs/records/07.json).

### Case 08: Wrong color; missing requested object; invented lettering

Source: COCO 13348. Visible source objects include airplane, person, truck.

Planned category: color_leakage. Related papers: StructureDiffusion; GenEval.

Generation model: `stabilityai/sd-turbo` at revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`. Seed: 202608.

Exact prompt:

> A photo of a bright red airplane beside a white airport truck. The runway and sky are neutral colors. Both objects are visible.

Observation: The source shows a white airplane, airport equipment, and people. The output invents a new airplane and distorted airline-like lettering. It keeps the airplane mostly white with red markings and does not show a clear white truck beside it.

Limit: Red color leakage into the neutral background is not clearly demonstrated. Do not report it as confirmed.

![Case 08: original, generated, and segmentation overlay](outputs/comparisons/08.png)

Detected objects in the generated image:

| Instance | Model label | Confidence | Mask pixels | Full image pixels | Area (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | airplane | 0.990 | 23276 | 262144 | 8.879 |
| 2 | car | 0.843 | 231 | 262144 | 0.088 |
| 3 | car | 0.527 | 448 | 262144 | 0.171 |

Full settings: [case 08 record](outputs/records/08.json).

### Case 09: Incorrect pose and spatial relation; changed object shapes

Source: COCO 14439. Visible source objects include person, kite, chair.

Planned category: spatial_relation. Related papers: GenEval; Getting it Right.

Generation model: `stabilityai/sd-turbo` at revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`. Seed: 202609.

Exact prompt:

> A photo of a kite lying on the grass below a person who stands on a chair. The kite, person, and chair are all visible.

Observation: The source shows several people flying a large colorful kite. The output invents a view from above with one person seated on a chair and kite-like shapes. The person is not standing on the chair as requested.

Limit: The full requested person-chair-kite arrangement is not satisfied. Some kite parts are ambiguous.

![Case 09: original, generated, and segmentation overlay](outputs/comparisons/09.png)

Detected objects in the generated image:

| Instance | Model label | Confidence | Mask pixels | Full image pixels | Area (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | person | 0.994 | 12491 | 262144 | 4.765 |
| 2 | backpack | 0.663 | 1005 | 262144 | 0.383 |
| 3 | kite | 0.619 | 934 | 262144 | 0.356 |
| 4 | laptop | 0.555 | 38758 | 262144 | 14.785 |
| 5 | chair | 0.516 | 5969 | 262144 | 2.277 |

Full settings: [case 09 record](outputs/records/09.json).

### Case 10: Negation failure; added objects

Source: COCO 17182. Visible source objects include book, chair.

Planned category: missing_objects. Related papers: StructureDiffusion; GenEval; Getting it Right.

Generation model: `stabilityai/sd-turbo` at revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`. Seed: 202610.

Exact prompt:

> A photo of a classroom with books and a blackboard, with no chairs anywhere. Keep the room recognizable.

Observation: The source shows a classroom desk with books and a blackboard. The output invents a much larger classroom, many desks and chairs, and new writing. The prompt explicitly asked for no chairs, but many chairs are visible.

Limit: The planned missing-chair edit failed. The observed result instead demonstrates added objects and failure to follow negation.

![Case 10: original, generated, and segmentation overlay](outputs/comparisons/10.png)

Detected objects in the generated image:

| Instance | Model label | Confidence | Mask pixels | Full image pixels | Area (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | potted plant | 0.995 | 1226 | 262144 | 0.468 |
| 2 | chair | 0.991 | 4917 | 262144 | 1.876 |
| 3 | chair | 0.971 | 2689 | 262144 | 1.026 |
| 4 | chair | 0.961 | 7830 | 262144 | 2.987 |
| 5 | chair | 0.897 | 2520 | 262144 | 0.961 |
| 6 | dining table | 0.892 | 1058 | 262144 | 0.404 |
| 7 | chair | 0.852 | 1036 | 262144 | 0.395 |
| 8 | dining table | 0.851 | 1192 | 262144 | 0.455 |
| 9 | chair | 0.738 | 1739 | 262144 | 0.663 |
| 10 | chair | 0.725 | 1893 | 262144 | 0.722 |
| 11 | chair | 0.722 | 1212 | 262144 | 0.462 |
| 12 | dining table | 0.665 | 1129 | 262144 | 0.431 |
| 13 | dining table | 0.659 | 3523 | 262144 | 1.344 |
| 14 | dining table | 0.650 | 2453 | 262144 | 0.936 |
| 15 | dining table | 0.629 | 1130 | 262144 | 0.431 |
| 16 | dining table | 0.577 | 433 | 262144 | 0.165 |
| 17 | dining table | 0.525 | 31645 | 262144 | 12.072 |

Full settings: [case 10 record](outputs/records/10.json).

## What the measurements cannot prove

Mask R-CNN was trained on COCO object classes. Unusual images can confuse it. In case 09 it labels a large image region as a laptop, which is not supported by our visual review. It also gives several racket detections in case 02 and bowl labels for parts of the meal in case 06. We preserve these results so the model's mistakes remain visible. Do not treat every class label as a confirmed object.

The detector does not check color, material, relative size, negation, or factual truth. Our comments about these properties come from visual review, not from an automatic accuracy score. A missing detection does not prove object absence. A generated object area can change because of layout, padding, or a bad mask, not only because the object became larger.

## Connection to the papers

StructureDiffusion discusses attribute binding, missing objects, and mixed features. GenEval measures object presence, number, color, and position. Getting it Right studies spatial consistency and also discusses negation. Our cases illustrate parts of these topics. We do not reproduce their methods or claim that all their reported failure categories were observed here. See REFERENCES.md for sources.

## Before submission

The assistant ran the code and reviewed the saved results. Both students must understand the code, run it themselves as required by the brief, check the observations, and add their names. If the images change, update visual_review.json and the analysis. The assignment brief does not specify a word count or an output file format.
