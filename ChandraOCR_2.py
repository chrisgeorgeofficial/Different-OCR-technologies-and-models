"""
Chandra OCR 2 - Demo Script
============================
Demonstrates the capabilities of Chandra OCR 2 (datalab-to/chandra-ocr-2):
- Document to Markdown conversion
- Layout-aware OCR with bounding boxes
- Table extraction
- Math/equation recognition
- Handwriting recognition
- Multilingual OCR (90+ languages)
- Image captioning
- Chart/diagram extraction (Mermaid)

Usage:
    Method 1 (HuggingFace - local inference):
        python ChandraOCR_2.py --method hf --input document.png

    Method 2 (vLLM - recommended for production):
        First start server: chandra_vllm
        Then: python ChandraOCR_2.py --method vllm --input document.png

    CLI shortcut:
        chandra input.pdf ./output --method hf
"""

import argparse
import os
import sys
from pathlib import Path

from PIL import Image


def load_images_from_input(input_path: str, max_pages: int = None):
    """
    Load image(s) from an input file. Supports PNG, JPG, and PDF.
    For PDFs, renders each page as a PIL Image using pypdfium2.

    Args:
        input_path: Path to image or PDF file.
        max_pages: Maximum number of pages to process (None = all).

    Returns:
        List of (PIL.Image, page_label) tuples.
    """
    ext = Path(input_path).suffix.lower()

    if ext == ".pdf":
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(input_path)
        n_pages = len(pdf)
        if max_pages:
            n_pages = min(n_pages, max_pages)
        print(f"[PDF] Loaded {len(pdf)} pages, processing {n_pages}...")
        images = []
        for i in range(n_pages):
            page = pdf[i]
            # Render at 300 DPI for good OCR quality
            bitmap = page.render(scale=300/72)
            pil_image = bitmap.to_pil()
            images.append((pil_image, f"page_{i+1}"))
        pdf.close()
        return images
    else:
        img = Image.open(input_path)
        return [(img, "image")]


def run_hf_inference(images, prompt_type: str = "ocr_layout"):
    """
    Run Chandra OCR 2 using HuggingFace Transformers (local GPU inference).

    Args:
        images: List of (PIL.Image, label) tuples from load_images_from_input.
        prompt_type: One of 'ocr_layout', 'ocr', 'description', 'chart', 'layout'.
    """
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from chandra.model.hf import generate_hf
    from chandra.model.schema import BatchInputItem
    from chandra.output import parse_markdown

    print(f"[HF] Loading model: datalab-to/chandra-ocr-2 ...")
    model = AutoModelForImageTextToText.from_pretrained(
        "datalab-to/chandra-ocr-2",
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    model.processor = AutoProcessor.from_pretrained("datalab-to/chandra-ocr-2")
    model.processor.tokenizer.padding_side = "left"

    print(f"[HF] Processing {len(images)} image(s) with prompt_type='{prompt_type}'...")

    batch = [
        BatchInputItem(
            image=img,
            prompt_type=prompt_type
        )
        for img, label in images
    ]

    results = generate_hf(batch, model)

    all_markdown = []
    for (img, label), result in zip(images, results):
        markdown = parse_markdown(result.raw)
        all_markdown.append((label, markdown, result))

    return all_markdown


def run_vllm_inference(images, prompt_type: str = "ocr_layout"):
    """
    Run Chandra OCR 2 using vLLM server (must start server first with `chandra_vllm`).

    Args:
        images: List of (PIL.Image, label) tuples from load_images_from_input.
        prompt_type: One of 'ocr_layout', 'ocr', 'description', 'chart', 'layout'.
    """
    from chandra.model import InferenceManager
    from chandra.model.schema import BatchInputItem

    print(f"[vLLM] Connecting to vLLM server...")
    manager = InferenceManager(method="vllm")

    print(f"[vLLM] Processing {len(images)} image(s) with prompt_type='{prompt_type}'...")

    batch = [
        BatchInputItem(
            image=img,
            prompt_type=prompt_type
        )
        for img, label in images
    ]

    results = manager.generate(batch)

    all_markdown = []
    for (img, label), result in zip(images, results):
        all_markdown.append((label, result.markdown, result))

    return all_markdown


def run_cli_demo(input_path: str, output_dir: str, method: str = "hf"):
    """
    Run Chandra OCR 2 via the CLI (processes PDFs/images to an output folder).
    This is a convenience wrapper around the `chandra` CLI command.
    """
    import subprocess

    cmd = ["chandra", input_path, output_dir, "--method", method]
    print(f"[CLI] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode == 0:
        print(f"[CLI] Output saved to: {output_dir}")
        print(result.stdout)
    else:
        print(f"[CLI] Error: {result.stderr}")

    return result.returncode


def demo_prompt_types(image_path: str, method: str = "hf"):
    """
    Demonstrate different prompt types available in Chandra OCR 2.

    Prompt types:
        - ocr_layout: Full OCR with layout blocks and bounding boxes (default)
        - ocr: Plain text OCR without layout information
        - description: Image description/captioning
        - chart: Structured data extraction from charts
        - layout: Layout blocks only (no text)
    """
    prompt_types = ["ocr_layout", "ocr", "description"]
    images = load_images_from_input(image_path, max_pages=1)  # Use first page for demo

    for ptype in prompt_types:
        print(f"\n{'='*60}")
        print(f"  Prompt Type: {ptype}")
        print(f"{'='*60}\n")

        if method == "hf":
            results = run_hf_inference(images, prompt_type=ptype)
        else:
            results = run_vllm_inference(images, prompt_type=ptype)

        for label, markdown, _ in results:
            print(f"[{label}]")
            print(markdown[:2000])  # Print first 2000 chars
        print("\n")


def main():
    parser = argparse.ArgumentParser(
        description="Chandra OCR 2 - State of the art OCR demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic OCR with HuggingFace (local)
  python ChandraOCR_2.py --method hf --input document.png

  # OCR with vLLM server (start server first: chandra_vllm)
  python ChandraOCR_2.py --method vllm --input document.png

  # Try different prompt types
  python ChandraOCR_2.py --method hf --input document.png --prompt-type description

  # Use CLI to process a PDF
  python ChandraOCR_2.py --method cli --input document.pdf --output ./output

  # Demo all prompt types
  python ChandraOCR_2.py --method hf --input document.png --demo-all
        """
    )
    parser.add_argument(
        "--method", choices=["hf", "vllm", "cli"],
        default="hf",
        help="Inference method: hf (HuggingFace local), vllm (vLLM server), cli (command line)"
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to input image (PNG/JPG) or PDF"
    )
    parser.add_argument(
        "--output", default="./output",
        help="Output directory (for CLI method)"
    )
    parser.add_argument(
        "--prompt-type", default="ocr_layout",
        choices=["ocr_layout", "ocr", "description", "chart", "layout"],
        help="Prompt type for OCR processing"
    )
    parser.add_argument(
        "--max-pages", type=int, default=None,
        help="Maximum number of PDF pages to process (default: all)"
    )
    parser.add_argument(
        "--demo-all", action="store_true",
        help="Demo all prompt types on the input image"
    )
    parser.add_argument(
        "--save-output", type=str, default=None,
        help="Save markdown output to this file"
    )

    args = parser.parse_args()

    # Validate input
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    # Run demo of all prompt types
    if args.demo_all:
        demo_prompt_types(args.input, method=args.method)
        return

    # Run inference based on method
    if args.method == "cli":
        run_cli_demo(args.input, args.output)
        return

    # Load images (handles both PDFs and image files)
    images = load_images_from_input(args.input, max_pages=args.max_pages)

    print(f"\n{'='*60}")
    print(f"  Chandra OCR 2 - {args.method.upper()} Inference")
    print(f"  Input: {args.input}")
    print(f"  Pages/Images: {len(images)}")
    print(f"  Prompt Type: {args.prompt_type}")
    print(f"{'='*60}\n")

    if args.method == "hf":
        results = run_hf_inference(images, prompt_type=args.prompt_type)
    else:
        results = run_vllm_inference(images, prompt_type=args.prompt_type)

    full_output = []
    for label, markdown, _ in results:
        print(f"\n--- [{label}] ---\n")
        print(markdown)
        full_output.append(f"<!-- {label} -->\n{markdown}")

    # Save output if requested
    if args.save_output:
        output_path = Path(args.save_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined = "\n\n---\n\n".join(full_output)
        output_path.write_text(combined, encoding="utf-8")
        print(f"\n[Saved output to: {args.save_output}]")


if __name__ == "__main__":
    main()
