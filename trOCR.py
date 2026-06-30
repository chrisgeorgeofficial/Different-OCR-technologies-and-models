"""
TrOCR - Transformer-based Optical Character Recognition
Uses microsoft/trocr-base-handwritten for handwritten text recognition.

TrOCR works on single-line text images, so for full pages we:
1. Convert each PDF page to an image
2. Segment the image into horizontal line crops
3. Run TrOCR on each line crop
4. Combine results into full-page text
"""

import os
import logging
import torch
import numpy as np
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import fitz  # PyMuPDF

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# --- Configuration ---
MODEL_NAME = "microsoft/trocr-base-handwritten"
OUTPUT_DIR = "output"
TEST_PDFS_DIR = "test pdfs"
DPI = 300
MAX_NEW_TOKENS = 128  # Max tokens per line during generation
MIN_LINE_HEIGHT = 10  # Minimum pixel height to consider a line crop valid
LINE_GAP_THRESHOLD = 5  # Minimum gap (pixels) between text lines to split
BINARIZE_THRESHOLD = 200  # Pixel value below this is considered ink (0-255)


def load_model(model_name: str = MODEL_NAME):
    """Load TrOCR processor and model."""
    logger.info(f"Loading TrOCR model: {model_name}")
    processor = TrOCRProcessor.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VisionEncoderDecoderModel.from_pretrained(model_name).to(device)
    model.eval()
    logger.info(f"Model loaded on {device}")
    return processor, model, device


def recognize_single_image(image: Image.Image, processor, model, device) -> str:
    """Run TrOCR inference on a single (line-level) image."""
    image = image.convert("RGB")
    pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        generated_ids = model.generate(pixel_values, max_new_tokens=MAX_NEW_TOKENS)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text.strip()


def segment_into_lines(page_image: Image.Image) -> list[Image.Image]:
    """
    Segment a full-page image into horizontal line crops using
    adaptive valley detection on the row-projection profile.
    Works on ruled/lined paper where row sums never reach zero.
    """
    gray = page_image.convert("L")
    img_array = np.array(gray)

    # Binarize: dark pixels = 1, light pixels = 0
    binary = (img_array < BINARIZE_THRESHOLD).astype(np.uint8)
    row_sums = binary.sum(axis=1)

    # Adaptive threshold: use a fraction of the median of non-zero rows
    nonzero_sums = row_sums[row_sums > 0]
    if len(nonzero_sums) == 0:
        return []
    valley_threshold = max(nonzero_sums.median() if hasattr(nonzero_sums, 'median') else np.median(nonzero_sums), 1) * 0.35
    valley_threshold = max(valley_threshold, img_array.shape[1] * 0.02)  # at least 2% of width
    logger.info(f"  Line segmentation: valley_threshold={valley_threshold:.0f}, median_row_sum={np.median(nonzero_sums):.0f}")

    # Find runs of rows below the valley threshold (gaps between lines)
    in_line = False
    line_regions = []
    start = 0
    for y, val in enumerate(row_sums):
        if val > valley_threshold and not in_line:
            start = y
            in_line = True
        elif val <= valley_threshold and in_line:
            if y - start >= MIN_LINE_HEIGHT:
                line_regions.append((start, y))
            in_line = False
    if in_line and len(row_sums) - start >= MIN_LINE_HEIGHT:
        line_regions.append((start, len(row_sums)))

    # Merge regions that are very close (likely same line)
    merged = []
    for region in line_regions:
        if merged and region[0] - merged[-1][1] < LINE_GAP_THRESHOLD:
            merged[-1] = (merged[-1][0], region[1])
        else:
            merged.append(region)

    # Crop each line with a small vertical padding
    width = page_image.width
    line_images = []
    for top, bottom in merged:
        pad = 5
        top_padded = max(0, top - pad)
        bottom_padded = min(page_image.height, bottom + pad)
        crop = page_image.crop((0, top_padded, width, bottom_padded))
        line_images.append(crop)

    return line_images


def process_page_image(page_image: Image.Image, processor, model, device,
                       save_debug: bool = True, debug_prefix: str = "debug") -> str:
    """Segment a full page into lines and recognize each."""
    lines = segment_into_lines(page_image)
    if not lines:
        logger.warning("No text lines detected on this page.")
        return ""

    logger.info(f"  Detected {len(lines)} text line(s)")

    if save_debug:
        debug_dir = os.path.join(OUTPUT_DIR, "debug_lines")
        os.makedirs(debug_dir, exist_ok=True)
        page_image.save(os.path.join(debug_dir, f"{debug_prefix}_full_page.png"))
        for i, line_img in enumerate(lines):
            line_img.save(os.path.join(debug_dir, f"{debug_prefix}_line_{i+1}.png"))
        logger.info(f"  Debug line images saved to {debug_dir}/")

    results = []
    for i, line_img in enumerate(lines):
        text = recognize_single_image(line_img, processor, model, device)
        if text:
            results.append(text)
            logger.info(f"    Line {i+1}: {text[:80]}{'...' if len(text) > 80 else ''}")
    return "\n".join(results)


def pdf_page_to_image(page, dpi: int = DPI) -> Image.Image:
    """Convert a PyMuPDF page to a PIL Image."""
    pix = page.get_pixmap(dpi=dpi)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


def process_pdf(pdf_path: str, processor, model, device) -> str:
    """Process all pages of a PDF through TrOCR."""
    doc = fitz.open(pdf_path)
    all_text = []

    for page_num in range(len(doc)):
        logger.info(f"Processing page {page_num + 1}/{len(doc)}")
        page = doc[page_num]
        page_image = pdf_page_to_image(page)
        page_text = process_page_image(page_image, processor, model, device,
                                       debug_prefix=f"page_{page_num+1}")
        all_text.append(f"--- Page {page_num + 1} ---\n{page_text}")

    doc.close()
    return "\n\n".join(all_text)


def process_image_file(image_path: str, processor, model, device) -> str:
    """Process a standalone image file through TrOCR."""
    image = Image.open(image_path).convert("RGB")
    return process_page_image(image, processor, model, device)


def run_demo(processor, model, device):
    """Quick demo using a sample handwritten image from the IAM dataset."""
    import requests

    url = "https://fki.tic.heia-fr.ch/static/img/a01-122-02.jpg"
    logger.info("Downloading demo image from IAM dataset...")
    try:
        image = Image.open(requests.get(url, stream=True, timeout=10).raw).convert("RGB")
        text = recognize_single_image(image, processor, model, device)
        print(f"\n[Demo] Recognized text: {text}\n")
        return text
    except Exception as e:
        logger.warning(f"Demo image download failed ({e}). Skipping demo.")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    processor, model, device = load_model()

    # 1. Run quick demo with IAM handwritten sample
    print("=" * 60)
    print("TrOCR Handwritten Text Recognition")
    print("=" * 60)
    run_demo(processor, model, device)

    # 2. Process test PDFs
    if os.path.isdir(TEST_PDFS_DIR):
        pdf_files = [f for f in os.listdir(TEST_PDFS_DIR) if f.lower().endswith(".pdf")]
        for pdf_file in pdf_files:
            pdf_path = os.path.join(TEST_PDFS_DIR, pdf_file)
            logger.info(f"\nProcessing PDF: {pdf_file}")
            result_text = process_pdf(pdf_path, processor, model, device)

            # Save result
            base_name = os.path.splitext(pdf_file)[0]
            output_path = os.path.join(OUTPUT_DIR, f"{base_name}_TrOCR_Result.md")
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(f"# TrOCR Result: {pdf_file}\n\n")
                f.write(f"**Model:** {MODEL_NAME}\n\n")
                f.write(result_text)

            print(f"\n{'=' * 60}")
            print(f"Results for: {pdf_file}")
            print(f"{'=' * 60}")
            print(result_text)
            print(f"\nSaved to: {output_path}")
    else:
        logger.warning(f"Test PDFs directory '{TEST_PDFS_DIR}' not found.")


if __name__ == "__main__":
    main()
