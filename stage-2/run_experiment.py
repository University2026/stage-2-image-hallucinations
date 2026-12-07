from pathlib import Path
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version


ROOT = Path(__file__).resolve().parent
PROMPT = "Add one floating red stop sign with no pole. Keep the original scene."
GENERATOR = f"Rule-based Pillow compositor {pillow_version} (no trained generator)"
SEGMENTER = f"OpenCV GrabCut {cv2.__version__}"
GRABCUT_MARGIN = 5
GRABCUT_ITERATIONS = 5
SEED = 42


def draw_sign(size):
    """Draw the sign and keep its exact outline for checking the result."""
    sign = Image.new("RGBA", (size, size))
    draw = ImageDraw.Draw(sign)
    cut = round(size * 0.29)
    end = size - 1
    corners = [
        (cut, 0), (end - cut, 0), (end, cut), (end, end - cut),
        (end - cut, end), (cut, end), (0, end - cut), (0, cut),
    ]
    draw.polygon(corners, fill="#b51f30", outline="#fff7ec", width=max(2, size // 23))
    font_size = round(size * 0.27)
    draw.text((size / 2, size / 2), "STOP", font=ImageFont.load_default(size=font_size),
              fill="#fff7ec", anchor="mm")
    return sign


def segment_sign(image, box):
    """Give GrabCut a loose box around the sign. It finds the pixels inside."""
    pixels = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    labels = np.zeros(pixels.shape[:2], dtype=np.uint8)
    background = np.zeros((1, 65), dtype=np.float64)
    foreground = np.zeros((1, 65), dtype=np.float64)
    cv2.setRNGSeed(SEED)
    cv2.grabCut(pixels, labels, box, background, foreground,
                GRABCUT_ITERATIONS, cv2.GC_INIT_WITH_RECT)
    return np.isin(labels, [cv2.GC_FGD, cv2.GC_PR_FGD])


def run_case(case):
    image_id = case["id"]
    filename = f"{image_id:012d}"
    with Image.open(ROOT / "originals" / f"{filename}.jpg") as photo:
        original = photo.convert("RGB")

    x, y, size = (case[key] for key in ("x", "y", "size"))
    margin = GRABCUT_MARGIN
    if not (margin <= x and margin <= y and
            x + size + margin <= original.width and y + size + margin <= original.height):
        raise ValueError(f"The sign and its margin do not fit in image {image_id}")

    # The prompt describes this rule. The program uses the saved coordinates.
    sign = draw_sign(size)
    edited = original.copy()
    edited.paste(sign, (x, y), sign.getchannel("A"))
    edited.save(ROOT / "generated" / f"{filename}.png")

    # The exact mask is only for checking GrabCut. GrabCut does not read it.
    exact_mask = np.zeros((original.height, original.width), dtype=bool)
    exact_mask[y:y + size, x:x + size] = np.asarray(sign.getchannel("A")) > 0
    box = (x - margin, y - margin, size + 2 * margin, size + 2 * margin)
    mask = segment_sign(edited, box)
    Image.fromarray(mask.astype(np.uint8) * 255).save(ROOT / "masks" / f"{filename}.png")

    overlap = np.count_nonzero(mask & exact_mask) / np.count_nonzero(mask | exact_mask)
    return {
        "image_id": filename, "original_objects": ", ".join(case["objects"]),
        "hallucination": case["observation"], "prompt": PROMPT,
        "generator": GENERATOR, "segmentation_model": SEGMENTER,
        "x": x, "y": y, "sign_size_px": size, "grabcut_box": str(box),
        "grabcut_iterations": GRABCUT_ITERATIONS, "seed": SEED,
        "image_pixels": mask.size, "sign_pixels": np.count_nonzero(mask),
        "sign_area_percent": 100 * mask.mean(),
        "exact_area_percent": 100 * exact_mask.mean(),
        "mask_iou": overlap,
    }


def save_chart(results):
    """Show the measured area and the exact area for each image."""
    positions = np.arange(len(results))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(positions - 0.18, results["sign_area_percent"], 0.36, label="GrabCut")
    ax.bar(positions + 0.18, results["exact_area_percent"], 0.36, label="Exact outline")
    ax.set(xticks=positions, xticklabels=results["image_id"].astype(int),
           xlabel="COCO image ID", ylabel="Percent of the full image")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "sign-area.png", dpi=150)
    plt.close(fig)


def main():
    cases = json.loads((ROOT / "settings.json").read_text(encoding="utf-8"))
    for folder in ("generated", "masks", "results"):
        (ROOT / folder).mkdir(exist_ok=True)
    results = pd.DataFrame(run_case(case) for case in cases)
    results.to_csv(ROOT / "results" / "measurements.csv", index=False, float_format="%.6f")
    save_chart(results)
    print(results[["image_id", "sign_area_percent", "mask_iou"]].to_string(index=False))


if __name__ == "__main__":
    main()
