import csv
from pathlib import Path

import kagglehub
from PIL import Image
import questionary
from tqdm import tqdm

from math_ocr.math_ocr import MathOCR

from math_ocr.ocrs.pix2text import Pix2TextMathOCR
from math_ocr.ocrs.unimernet import UnimernetMathOCR
from cdm import calculate_cdm_accuracy

# Download latest version
path = kagglehub.dataset_download("jungomi/chrome-png")
images_path = Path(path) / "data/test/2016"
image_paths = list(images_path.iterdir())
image_paths.sort(key=lambda path: path.name)

ground_truth_path = Path(path) / "data/groundtruth_2016.tsv"
ground_truths = list(csv.reader(open(ground_truth_path, "r"), delimiter="\t"))
ground_truths.sort(key=lambda row: row[0])


def evaluate_math_ocr(ocr_model: MathOCR, images, ground_truths):
    correct = 0
    total_accuracy = 0

    pbar = tqdm(
        zip(images, ground_truths), total=len(ground_truths), desc="OCR evaluation"
    )
    for i, (img, (test_name, target_latex)) in enumerate(pbar):
        pred = ocr_model.recognize_math(img)
        print(
            f"Prediction {test_name}: {pred.text} ({pred.confidence:.2f}) vs {target_latex}"
        )
        accuracy = calculate_cdm_accuracy(pred.text, target_latex)
        total_accuracy += accuracy

        pbar.set_postfix({"accuracy": f"{total_accuracy / (i + 1):.2%}"})
    accuracy = correct / len(ground_truths)
    return accuracy


if __name__ == "__main__":
    models_map = {
        "Pix2Text (from breezedeus)": Pix2TextMathOCR,
        "UniMERNet (from MinerU)": UnimernetMathOCR,
    }
    model_name = questionary.select(
        "Choose which OCR Model to benchmark:", choices=list(models_map.keys())
    ).ask()
    math_ocr = models_map[model_name]()

    accuracy = evaluate_math_ocr(
        math_ocr, (Image.open(path) for path in image_paths), ground_truths
    )
    print(f"Total accuracy: {accuracy * 100:.2f}%")
