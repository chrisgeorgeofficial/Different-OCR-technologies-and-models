# Different OCR Technologies & Models

A repo to explore and compare different OCR and text recognition models & technologies.

---

## 1. Chandra OCR 2

**Model:** [datalab-to/chandra-ocr-2](https://huggingface.co/datalab-to/chandra-ocr-2)  
**Size:** 4B parameters | **License:** OpenRAIL-M (free for research/personal/startups <$2M)

### What it does

- Converts documents (PDF/images) to Markdown, HTML, or JSON with layout preservation
- Handwriting recognition (cursive, forms, math)
- Table, math/equation, chart extraction
- 90+ language support
- Image captioning & Mermaid diagram generation
- Layout blocks with bounding boxes

### Benchmarks

- **85.8%** olmOCR bench (SOTA)
- **77.8%** multilingual (43 languages)
- **72.7%** multilingual (90 languages)

### Setup

```bash
# Create virtual environment (Python 3.11)
py -3.11 -m venv venv

# Activate (Windows)
.\venv\Scripts\activate

# Install with HuggingFace support
pip install chandra-ocr[hf] pillow

# Or install from requirements.txt
pip install -r requirements.txt
```

### Usage — Python Script

```bash
# Basic OCR on an image
python ChandraOCR_2.py --method hf --input document.png

# OCR on a PDF
python ChandraOCR_2.py --method hf --input "test pdfs\your_file.pdf"

# Limit to first N pages (faster testing)
python ChandraOCR_2.py --method hf --input "test pdfs\your_file.pdf" --max-pages 3

# Save output to markdown file
python ChandraOCR_2.py --method hf --input "test pdfs\your_file.pdf" --save-output output/result.md

# Try all prompt types on one image
python ChandraOCR_2.py --method hf --input document.png --demo-all
```

### Usage — Built-in CLI

```bash
# Process PDF to output folder
chandra input.pdf ./output --method hf

# Launch interactive web app
chandra_app
```

### Usage — vLLM (recommended for production/batch)

```bash
# Start the vLLM server
chandra_vllm

# Then run inference against it
python ChandraOCR_2.py --method vllm --input "test pdfs\your_file.pdf"
```

### Prompt Types

| Flag          | Description                                            |
| ------------- | ------------------------------------------------------ |
| `ocr_layout`  | Full OCR with layout blocks & bounding boxes (default) |
| `ocr`         | Plain text extraction only                             |
| `description` | Image/document captioning                              |
| `chart`       | Structured data extraction from charts                 |
| `layout`      | Layout block detection only (no text)                  |

### Hardware Requirements

- **GPU (recommended):** ~10GB VRAM for bfloat16 inference (NVIDIA CUDA 12.1+)
- **CPU:** Works but significantly slower
- **First run:** Downloads ~8GB model from HuggingFace

### References

- HuggingFace: https://huggingface.co/datalab-to/chandra-ocr-2
- Blog: https://www.datalab.to/blog/chandra-2
- GitHub: https://github.com/datalab-to/chandra
- Playground: https://www.datalab.to/playground

---

## Project Structure

```
├── ChandraOCR_2.py          # Chandra OCR 2 demo script
├── requirements.txt         # Python dependencies
├── test pdfs/               # Test documents for OCR
│   └── *.pdf
├── output/                  # OCR output files
└── venv/                    # Python virtual environment
```

---

## Adding New OCR Models

When adding a new OCR model to this repo:

1. Create a new Python script (e.g., `TesseractOCR.py`, `PaddleOCR.py`)
2. Add its dependencies to `requirements.txt`
3. Add usage instructions to this README under a new numbered section
