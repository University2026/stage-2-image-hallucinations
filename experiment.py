"""Stage 2: make images, measure objects, and save easy-to-read results."""

# Standard Python tools help us read files, save settings, and check file contents.
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time
from urllib.request import urlretrieve

# Keep downloaded weights and plotting caches inside this project by default.
# An existing environment setting still takes priority, for example on Colab.
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

# NumPy works with pixels. Pandas saves tables. Pillow opens and saves images.
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

# PyTorch runs the two AI models. Diffusers makes the new images.
import torch
from diffusers import AutoPipelineForImage2Image
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn,
)

# Matplotlib saves figures without opening a window. This also works on a server.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# All project paths start at this file, so the command works from any folder.
CONFIG = ROOT / "cases.json"
REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"
MODEL_ID = "stabilityai/sd-turbo"


def save_json(path, value):
    # UTF-8 saves normal English text. Indentation makes the file easy to read.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def file_hash(path):
    # A hash identifies the exact file. It helps check that an input did not change.
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(cases):
    # Create separate folders for source images, new images, masks, and results.
    for folder in ["data/originals", "outputs/generated", "outputs/masks", "outputs/comparisons", "outputs/records"]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    for case in cases:
        # Download only the ten selected COCO images, not the whole dataset.
        path = ROOT / "data/originals" / f"{case['coco_id']:012d}.jpg"
        if not path.exists():
            urlretrieve(case["download_url"], path)
        # Stop if an input is damaged instead of using a bad image silently.
        with Image.open(path) as image:
            image.verify()


def generate(cases, device, force):
    # Reuse saved outputs by default. Use --force only when you want a new run.
    for case in cases:
        record_path = ROOT / "outputs/records" / f"{case['case_id']}.json"
        image_path = ROOT / "outputs/generated" / f"{case['case_id']}.png"
        if record_path.exists() and not force:
            # Do not quietly reuse an image made with an older prompt or changed settings.
            saved = json.loads(record_path.read_text(encoding="utf-8"))
            source_path = ROOT / "data/originals" / f"{case['coco_id']:012d}.jpg"
            valid = image_path.exists() and all(saved[k] == case[k] for k in ["prompt", "seed", "coco_id"])
            valid = valid and saved["model_revision"] == REVISION and saved["source_sha256"] == file_hash(source_path)
            valid = valid and saved["generated_sha256"] == file_hash(image_path)
            if not valid:
                raise ValueError(f"Saved case {case['case_id']} changed. Review it and use --force to regenerate.")
    pending = [c for c in cases if force or not (ROOT / "outputs/records" / f"{c['case_id']}.json").exists()]
    if not pending:
        print("All generated images already exist. Keeping the saved run.", flush=True)
        return
    # CPU uses float32. A GPU can use float16 to save memory.
    dtype = torch.float32 if device == "cpu" else torch.float16
    # This is a real diffusion model, not a drawing or a pasted object.
    pipe = AutoPipelineForImage2Image.from_pretrained(
        MODEL_ID, revision=REVISION, variant="fp16", torch_dtype=dtype,
    ).to(device)
    # Smaller attention blocks use less memory without changing the task.
    pipe.enable_attention_slicing()
    for case in pending:
        print(f"Generating {case['case_id']}: {case['target_error']}", flush=True)
        source = ROOT / "data/originals" / f"{case['coco_id']:012d}.jpg"
        # Resize with padding. Do not stretch the source or remove its edges.
        with Image.open(source) as opened:
            original = ImageOps.pad(opened.convert("RGB"), (512, 512), color=(127, 127, 127))
        # The CPU random generator keeps a recorded seed for each case.
        generator = torch.Generator(device="cpu").manual_seed(case["seed"])
        start = time.perf_counter()
        with torch.inference_mode():
            result = pipe(
                prompt=case["prompt"], image=original, generator=generator,
                num_inference_steps=4, strength=0.75, guidance_scale=0.0,
            )
        # Stop if a safety filter rejects an output. Do not submit a black image.
        flags = getattr(result, "nsfw_content_detected", None)
        if flags and any(flags):
            raise RuntimeError(f"Safety filter rejected {case['case_id']}; choose a new case.")
        destination = ROOT / "outputs/generated" / f"{case['case_id']}.png"
        result.images[0].save(destination)
        # Save the exact prompt and settings beside every generated image.
        record = dict(case)
        record.update({
            "generator_model": MODEL_ID, "model_revision": REVISION,
            "pipeline": type(pipe).__name__, "scheduler": type(pipe.scheduler).__name__,
            "scheduler_config": dict(pipe.scheduler.config),
            "num_inference_steps": 4, "strength": 0.75, "guidance_scale": 0.0,
            "effective_denoising_steps": 3, "negative_prompt": None,
            "width": 512, "height": 512, "resize": "aspect-preserving resize and center pad",
            "padding_rgb": [127, 127, 127], "device": device, "dtype": str(dtype),
            "source_sha256": file_hash(source), "generated_sha256": file_hash(destination),
            "seconds": round(time.perf_counter() - start, 2),
            "generation_kind": "intentional source-changing prompt; target error is not an observed result",
            "safety_checker_present": pipe.safety_checker is not None,
        })
        save_json(ROOT / "outputs/records" / f"{case['case_id']}.json", record)


def detect(model, weights, image, threshold):
    # The model gives a class, confidence, box, and pixel mask for each object.
    with torch.inference_mode():
        prediction = model([weights.transforms()(image)])[0]
    objects = []
    for label, score, box, mask in zip(prediction["labels"], prediction["scores"], prediction["boxes"], prediction["masks"]):
        # Low-confidence detections are excluded. The threshold is saved in the report.
        if float(score) < threshold:
            continue
        binary = mask[0].numpy() >= 0.5
        objects.append({"name": weights.meta["categories"][int(label)],
                        "confidence": float(score), "box": box.numpy().tolist(), "mask": binary})
    return objects


def measure(cases, threshold):
    # Use a trained instance-segmentation model. CLIP alone cannot produce these masks.
    weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
    model = maskrcnn_resnet50_fpn(weights=weights).eval()
    rows, summaries = [], []
    for case in cases:
        case_id = case["case_id"]
        print(f"Measuring {case_id}", flush=True)
        source = ROOT / "data/originals" / f"{case['coco_id']:012d}.jpg"
        original = Image.open(source).convert("RGB")
        generated = Image.open(ROOT / "outputs/generated" / f"{case_id}.png").convert("RGB")
        # Segment both images independently. Do not reuse the source mask on the new image.
        original_objects = detect(model, weights, original, threshold)
        generated_objects = detect(model, weights, generated, threshold)
        for kind, image, objects in [("original", original, original_objects), ("generated", generated, generated_objects)]:
            for number, obj in enumerate(objects, 1):
                mask = obj["mask"]
                name = f"{case_id}_{kind}_{number:02d}_{obj['name'].replace(' ', '_')}.png"
                Image.fromarray(mask.astype(np.uint8) * 255).save(ROOT / "outputs/masks" / name)
                # This is a pixel-mask area, not the area of the bounding rectangle.
                rows.append({"case_id": case_id, "image_kind": kind, "object_number": number,
                             "object": obj["name"], "confidence": obj["confidence"],
                             "object_pixels": int(mask.sum()), "image_pixels": int(mask.size),
                             "area_percent": float(100 * mask.mean()), "width": image.width,
                             "height": image.height, "mask_file": f"outputs/masks/{name}",
                             "box_xyxy": json.dumps(obj["box"])})
        # Keep a row even when the detector finds nothing. Missing detection is not proof of absence.
        summaries.append({"case_id": case_id, "target_error": case["target_error"],
                          "original_detections": len(original_objects),
                          "generated_detections": len(generated_objects),
                          "expected_source_objects": ", ".join(case["source_objects"])})
        # Highlight all generated masks. Different colors show different detected objects.
        overlay = np.asarray(generated).copy()
        colors = plt.get_cmap("tab20")
        for n, obj in enumerate(generated_objects):
            color = np.array(colors(n % 20)[:3]) * 255
            overlay[obj["mask"]] = (0.5 * overlay[obj["mask"]] + 0.5 * color).astype(np.uint8)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, image, title in zip(axes, [original, generated, overlay], ["Original COCO image", "Generated image", "Model masks on generated image"]):
            ax.imshow(image)
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(f"{case_id}: target = {case['target_error']} (see analysis for observed result)")
        fig.tight_layout()
        fig.savefig(ROOT / "outputs/comparisons" / f"{case_id}.png", dpi=110)
        plt.close(fig)
    # Keep full decimal precision in CSV. The console shows rounded values for easy reading.
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "outputs/object_measurements.csv", index=False)
    pd.DataFrame(summaries).to_csv(ROOT / "outputs/case_summary.csv", index=False)
    # Save the model identity and thresholds so another person can check the measurements.
    save_json(ROOT / "outputs/segmentation_settings.json", {
        "model": "torchvision/maskrcnn_resnet50_fpn", "weights": "COCO_V1",
        "weights_url": weights.url, "confidence_threshold": threshold,
        "mask_probability_threshold": 0.5, "device": "cpu",
        "area_formula": "100 * foreground mask pixels / full image pixels",
        "warning": "Model estimates may be wrong. No detection does not prove absence. Masks can overlap.",
    })
    # A chart compares the largest detected generated object in each case.
    generated_rows = frame[frame.image_kind == "generated"]
    largest = generated_rows.groupby("case_id").area_percent.max().reindex([c["case_id"] for c in cases])
    fig, ax = plt.subplots(figsize=(10, 4))
    largest.plot.bar(ax=ax, color="#376a9f")
    ax.set(ylabel="Percent of full generated image", xlabel="Case", title="Largest detected object in each generated image")
    fig.tight_layout()
    fig.savefig(ROOT / "outputs/object_areas.png", dpi=150)
    plt.close(fig)
    print(generated_rows[["case_id", "object", "area_percent"]].to_string(index=False), flush=True)


def write_report(cases):
    # The visual review is written by a person inspecting the images, not by the detector.
    review_path = ROOT / "visual_review.json"
    if not review_path.exists():
        print("No visual_review.json found. Review the comparison images before writing the analysis.")
        return
    reviews = {r["case_id"]: r for r in json.loads(review_path.read_text(encoding="utf-8"))}
    for case in cases:
        # A visual explanation is valid only for the exact image that was reviewed.
        image_path = ROOT / "outputs/generated" / f"{case['case_id']}.png"
        if reviews[case["case_id"]]["generated_sha256"] != file_hash(image_path):
            raise ValueError("A generated image changed. Review it and update visual_review.json before making the report.")
    table = pd.read_csv(ROOT / "outputs/object_measurements.csv", dtype={"case_id": str})
    generated = table[table.image_kind == "generated"]
    summary = pd.read_csv(ROOT / "outputs/case_summary.csv", dtype={"case_id": str})
    # Show measured numbers from this run. Do not turn ten selected examples into a failure rate.
    lines = ["# Analysis of the saved run", "",
             "We used 10 COCO 2017 validation photos. Each original visibly contains at least two objects. We made one new image from each photo with SD-Turbo. We kept the first output of each of the ten saved prompts and seeds. We did not search for the best seed or replace failed target examples.", "",
             "These prompts intentionally change source details. A requested edit is not a prompt-following failure. We separately describe extra changes and failed prompt conditions. The results are a small demonstration, not a benchmark or a general failure rate.", "",
             "## Models and settings", "",
             f"Generator: `{MODEL_ID}`, revision `{REVISION}`. Pipeline: StableDiffusionImg2ImgPipeline. Four requested steps, strength 0.75, three actual denoising steps, guidance scale 0, CPU float32, 512 by 512 pixels. Seeds and exact prompts are below and in the JSON records.", "",
             "Segmenter: Torchvision Mask R-CNN ResNet-50 FPN, COCO_V1 weights, Torchvision 0.21.0 and PyTorch 2.6.0. We used confidence >= 0.5 and mask probability >= 0.5. Full software versions are in outputs/environment.json.", "",
             "## Quantitative results", "",
             f"There are {len(generated)} object detections across the 10 generated images and {len(table)-len(generated)} across the originals. Every generated image has at least one detection. Counts below are detector outputs, not verified ground-truth counts.", "",
             "| Case | Detections in original | Detections in generated | Largest generated mask (%) |", "| --- | ---: | ---: | ---: |"]
    for _, row in summary.iterrows():
        largest = generated[generated.case_id == row.case_id].area_percent.max()
        lines.append(f"| {row.case_id} | {row.original_detections} | {row.generated_detections} | {largest:.3f} |")
    lines += ["", "![Largest detected object in each generated image](outputs/object_areas.png)", "",
              "Area percent = 100 × object-mask pixels / full-image pixels. The generated canvas has 262,144 pixels. Padding is included in this denominator. Each instance is measured separately; overlapping masks may count the same pixel. These are model estimates, not exact object sizes.", "",
              "Clear observed examples include two horses instead of three (04), a microwave above rather than below the refrigerator (05), a missing separate bicycle (07), and chairs despite a no-chairs instruction (10). Color leakage and a swap of two object colors are not clearly confirmed in this run. The intended wood/fabric material swap is also not achieved.", "",
              "## Each image", ""]
    for case in cases:
        case_id = case["case_id"]
        review = reviews[case_id]
        record = json.loads((ROOT / "outputs/records" / f"{case_id}.json").read_text(encoding="utf-8"))
        lines += [f"### Case {case_id}: {review['observed_error']}", "",
                  f"Source: COCO {case['coco_id']}. Visible source objects include {', '.join(case['source_objects'])}.", "",
                  f"Planned category: {case['target_error']}. Related papers: {case['related_papers']}.", "",
                  f"Generation model: `{record['generator_model']}` at revision `{record['model_revision']}`. Seed: {record['seed']}.", "",
                  "Exact prompt:", "", f"> {case['prompt']}", "",
                  f"Observation: {review['observation']}", "",
                  f"Limit: {review['interpretation_limit']}", "",
                  f"![Case {case_id}: original, generated, and segmentation overlay](outputs/comparisons/{case_id}.png)", "",
                  "Detected objects in the generated image:", "",
                  "| Instance | Model label | Confidence | Mask pixels | Full image pixels | Area (%) |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        for _, row in generated[generated.case_id == case_id].iterrows():
            lines.append(f"| {row.object_number} | {row.object} | {row.confidence:.3f} | {row.object_pixels} | {row.image_pixels} | {row.area_percent:.3f} |")
        lines += ["", f"Full settings: [case {case_id} record](outputs/records/{case_id}.json).", ""]
    lines += ["## What the measurements cannot prove", "",
              "Mask R-CNN was trained on COCO object classes. Unusual images can confuse it. In case 09 it labels a large image region as a laptop, which is not supported by our visual review. It also gives several racket detections in case 02 and bowl labels for parts of the meal in case 06. We preserve these results so the model's mistakes remain visible. Do not treat every class label as a confirmed object.", "",
              "The detector does not check color, material, relative size, negation, or factual truth. Our comments about these properties come from visual review, not from an automatic accuracy score. A missing detection does not prove object absence. A generated object area can change because of layout, padding, or a bad mask, not only because the object became larger.", "",
              "## Connection to the papers", "",
              "StructureDiffusion discusses attribute binding, missing objects, and mixed features. GenEval measures object presence, number, color, and position. Getting it Right studies spatial consistency and also discusses negation. Our cases illustrate parts of these topics. We do not reproduce their methods or claim that all their reported failure categories were observed here. See REFERENCES.md for sources.", "",
              "## Before submission", "",
              "The assistant ran the code and reviewed the saved results. Both students must understand the code, run it themselves as required by the brief, check the observations, and add their names. If the images change, update visual_review.json and the analysis. The assignment brief does not specify a word count or an output file format.", ""]
    (ROOT / "ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    # These options let us run the full project or repeat only one part.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "generate", "measure"], default="all")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--force", action="store_true", help="Replace saved generation outputs")
    parser.add_argument("--threshold", type=float, default=0.5, help="Minimum object confidence")
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    # Limit CPU threads so this script leaves resources for other applications.
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    cases = json.loads(CONFIG.read_text(encoding="utf-8"))
    prepare(cases)
    # Record actual installed versions, not only the requested dependency versions.
    save_json(ROOT / "outputs/environment.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in ["torch", "torchvision", "diffusers", "transformers", "numpy", "pandas", "matplotlib", "Pillow", "accelerate", "huggingface-hub"]},
    })
    if args.stage in ["all", "generate"]:
        generate(cases, args.device, args.force)
    if args.stage in ["all", "measure"]:
        measure(cases, args.threshold)
        write_report(cases)
    print("Done. Open outputs/comparisons and outputs/object_measurements.csv.", flush=True)


# Run the program only when this file is called directly, not when it is imported.
if __name__ == "__main__":
    main()
