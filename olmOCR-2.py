"""
olmOCR-2: Document OCR using allenai/olmOCR-2-7B-1025
Based on: https://huggingface.co/allenai/olmOCR-2-7B-1025
"""

import os
# Fix Windows CUDA DLL loading (Python 3.8+ changed DLL search behavior)
if os.name == 'nt':
    cuda_path = os.environ.get('CUDA_PATH')
    if cuda_path:
        os.add_dll_directory(os.path.join(cuda_path, 'bin'))

import torch
import base64
from io import BytesIO
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
import pypdfium2 as pdfium

from olmocr.prompts import build_no_anchoring_v4_yaml_prompt


def render_pdf_page_to_base64png(pdf_path: str, page_num: int, target_longest_dim: int = 1288) -> str:
    """Render a PDF page to base64 PNG using pypdfium2 (no Poppler needed)."""
    pdf = pdfium.PdfDocument(pdf_path)
    # pypdfium2 uses 0-based page indexing
    page = pdf[page_num - 1]
    width, height = page.get_size()
    longest = max(width, height)
    scale = target_longest_dim / longest
    bitmap = page.render(scale=scale)
    pil_image = bitmap.to_pil()
    buf = BytesIO()
    pil_image.save(buf, format="PNG")
    pdf.close()
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def run_olmocr(pdf_path: str, page_number: int = 1, max_new_tokens: int = 2048):
    """
    Run olmOCR-2 on a PDF page and return the extracted text.
    """
    print(f"Loading model: allenai/olmOCR-2-7B-1025")
    # Use device_map="auto" to split model between GPU and CPU (7B model needs ~14GB, GPU has 4GB)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "allenai/olmOCR-2-7B-1025", torch_dtype=torch.float16, device_map="auto"
    ).eval()
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

    device = next(model.parameters()).device
    print(f"Using device: {device} (with auto offloading)")

    # Render the PDF page to a base64-encoded PNG (longest dim = 1288px)
    print(f"Rendering page {page_number} of: {pdf_path}")
    image_base64 = render_pdf_page_to_base64png(pdf_path, page_number, target_longest_dim=1288)

    # Build the prompt using olmOCR's built-in prompt builder
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": build_no_anchoring_v4_yaml_prompt()},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
            ],
        }
    ]

    # Apply chat template and process inputs
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    main_image = Image.open(BytesIO(base64.b64decode(image_base64)))

    inputs = processor(
        text=[text],
        images=[main_image],
        padding=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    # Generate output
    print("Running inference...")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            temperature=0.1,
            max_new_tokens=max_new_tokens,
            num_return_sequences=1,
            do_sample=True,
        )

    # Decode output (strip prompt tokens)
    prompt_length = inputs["input_ids"].shape[1]
    new_tokens = output[:, prompt_length:]
    text_output = processor.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

    return text_output[0]


if __name__ == "__main__":
    # Path to the test PDF
    pdf_path = os.path.join("test pdfs", "RuhaniUPSC-2023Rank-5MGP-Answer-Copy-GS-Paper-2-5.pdf")

    if not os.path.exists(pdf_path):
        print(f"Error: PDF not found at '{pdf_path}'")
        exit(1)

    # Run OCR on page 1
    result = run_olmocr(pdf_path, page_number=1, max_new_tokens=2048)

    print("\n" + "=" * 60)
    print("OCR Result:")
    print("=" * 60)
    print(result)

    # Save output
    os.makedirs("output", exist_ok=True)
    output_file = os.path.join("output", "olmOCR2_result.md")
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(result)
    print(f"\nResult saved to: {output_file}")
