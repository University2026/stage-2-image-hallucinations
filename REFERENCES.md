# References

1. Feng et al. (2023). *Training-Free Structured Diffusion Guidance for Compositional Text-to-Image Synthesis*. ICLR. [Paper](https://arxiv.org/abs/2212.05032). We use its descriptions of attribute leakage, swapped attributes, missing objects, and mixed object features. See Figures 1, 4, 5, and 11, and Appendix F for attributes beyond color.
2. Ghosh, Hajishirzi, and Schmidt (2023). *GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment*. [Paper](https://arxiv.org/abs/2310.11513). We use its categories for object presence, counting, colors, positions, and attribute binding. Its evaluation method also motivates our separate object measurements. We do not run the official GenEval benchmark.
3. Chatterjee et al. (2024). *Getting it Right: Improving Spatial Consistency in Text-to-Image Models*. [Project](https://spright-t2i.github.io/). We use its discussion of spatial relationships, relative sizes, and missing objects in spatial prompts. We do not train a SPRIGHT model or reproduce its experiments.
4. Stability AI. [SD-Turbo model card](https://huggingface.co/stabilityai/sd-turbo). Model revision is recorded in each generated image's JSON file. The card explains image-to-image generation and its limitations.
5. Torchvision. [Mask R-CNN ResNet-50 FPN](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html). We use the `COCO_V1` trained weights for instance segmentation.
6. [COCO dataset](https://cocodataset.org/). Our ten original photos come from its 2017 validation set. Individual image links are in `IMAGE_CREDITS.md`.

The three papers were supplied with the assignment discussion. They are background for the error categories. Stage 2 itself does not explicitly require implementing these papers.
