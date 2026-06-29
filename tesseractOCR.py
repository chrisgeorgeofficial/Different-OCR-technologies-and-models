import pytesseract
from PIL import Image
import os
import fitz
import logging
from datetime import datetime
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Set the Tesseract path if needed
#pytesseract.pytesseract.tesseract_cmd = r'C:\Users\ASUS\AppData\Local\Programs\Tesseract-OCR\tesseract.exe'

class PDFTextExtractor:
    def __init__(self, tesseract_cmd: str = None):
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    @staticmethod
    def _get_email_participants(email_data: Optional[Dict[str, Any]]) -> tuple[str, str]:
        if not email_data:
            return "", ""

        sender = email_data.get("from") or email_data.get("sender") or ""
        receiver = email_data.get("to") or email_data.get("receiver") or ""
        return sender, receiver

    def is_text_rotated_osd(self, page):
        """Uses Tesseract's OSD to detect if text is rotated."""
        try:
            pix = page.get_pixmap(dpi=150)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            osd = pytesseract.image_to_osd(img)
            angle_line = [line for line in osd.split("\n") if "Rotate:" in line]
            if angle_line:
                angle = int(angle_line[0].split(":")[1].strip())
                logger.info(f"OSD: Detected rotation angle: {angle}")
                return angle in (90, 270)
        except Exception as e:
            logger.warning(f"Tesseract OSD orientation detection failed: {e}")
        return False

    def get_page_text_with_spatial_info(self, page, source_type="fitz"):
        page_words_data = []
        if source_type == "fitz":
            word_list = page.get_text("words")
            for w_x0, w_y0, w_x1, w_y1, w_text, *_ in word_list:
                w_text_cleaned = w_text.strip()
                if w_text_cleaned:
                    page_words_data.append({
                        "text": w_text_cleaned,
                        "x0": float(w_x0),
                        "top": float(w_y0),
                        "x1": float(w_x1),
                        "bottom": float(w_y1),
                        "page_width": float(page.rect.width),
                        "page_height": float(page.rect.height)
                    })
            return page_words_data, bool(page_words_data)

        elif source_type == "tesseract":
            img_page_width, img_page_height = page.size
            ocr_data = pytesseract.image_to_data(page, lang='eng', output_type=pytesseract.Output.DICT)
            words_found_ocr = False
            for i in range(len(ocr_data['text'])):
                text = ocr_data['text'][i].strip()
                if text and int(ocr_data['conf'][i]) > 30:
                    words_found_ocr = True
                    x, y, w, h = ocr_data['left'][i], ocr_data['top'][i], ocr_data['width'][i], ocr_data['height'][i]
                    page_words_data.append({
                        "text": text,
                        "x0": float(x),
                        "top": float(y),
                        "x1": float(x + w),
                        "bottom": float(y + h),
                        "page_width": float(img_page_width),
                        "page_height": float(img_page_height),
                        "confidence": float(ocr_data['conf'][i])
                    })
            return page_words_data, words_found_ocr

    def create_rotated_pdf(self, pdf_path: str, output_path: str = None):
        if not os.path.exists(pdf_path):
            logger.error(f"PDF not found: {pdf_path}")
            return None

        if output_path is None:
            output_path = pdf_path

        try:
            doc = fitz.open(pdf_path)
            pages_rotated = 0

            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                logger.info(f"Processing page {page_num + 1}")

                if self.is_text_rotated_osd(page):
                    current_rotation = page.rotation
                    new_rotation = (current_rotation + 90) % 360
                    page.set_rotation(new_rotation)
                    logger.info(f"Rotated page {page_num + 1} by 90 degrees")
                    pages_rotated += 1

            doc.save(output_path, garbage=4, deflate=True)
            logger.info(f"Saved rotated PDF to: {output_path} ({pages_rotated} pages rotated)")
            return output_path

        except Exception as e:
            logger.error(f"Failed to rotate PDF: {e}")
            return None

    def extract_text_for_gpt_and_structure(
        self,
        pdf_path: str,
        email_data: Optional[Dict[str, Any]] = None,
        database: Any = None
    ):
        if not os.path.exists(pdf_path):
            logger.error(f"PDF not found: {pdf_path}")
            return None, pdf_path

        # Check for rotation and create rotated version
        working_path = os.path.splitext(pdf_path)[0] + "_rotated_temp.pdf"
        rotated_path = self.create_rotated_pdf(pdf_path, working_path) or pdf_path

        all_pages_structured_content = []

        try:
            doc = fitz.open(rotated_path)

            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                page_width = page.rect.width
                page_height = page.rect.height

                logger.info(f"Page {page_num + 1} dimensions: {page_width}x{page_height}")

                words_on_page, fitz_found_words = self.get_page_text_with_spatial_info(page, source_type="fitz")

                if fitz_found_words:
                    logger.info(f"Page {page_num + 1}: Extracted {len(words_on_page)} words with fitz")
                    all_pages_structured_content.append({
                        "page_number": page_num + 1,
                        "source": "fitz",
                        "page_width": page_width,
                        "page_height": page_height,
                        "words": words_on_page
                    })
                else:
                    logger.info(f"Page {page_num + 1}: fitz failed, trying OCR")

                    pix = page.get_pixmap(dpi=300)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

                    words_on_page_ocr, ocr_found_words = self.get_page_text_with_spatial_info(img, source_type="tesseract")

                    if ocr_found_words:
                        logger.info(f"Page {page_num + 1}: Extracted {len(words_on_page_ocr)} words with OCR")
                        all_pages_structured_content.append({
                            "page_number": page_num + 1,
                            "source": "tesseract",
                            "page_width": img.width,
                            "page_height": img.height,
                            "words": words_on_page_ocr
                        })
                    else:
                        logger.warning(f"Page {page_num + 1}: OCR failed")
                        all_pages_structured_content.append({
                            "page_number": page_num + 1,
                            "source": "tesseract_failed",
                            "page_width": img.width,
                            "page_height": img.height,
                            "words": []
                        })

            return all_pages_structured_content, rotated_path

        except Exception as e:
            logger.error(f"Error extracting from PDF: {e}")
            if database:
                sender, receiver = self._get_email_participants(email_data)
                error_message = f"Error extracting text from PDF {os.path.basename(pdf_path)}: {str(e)}"

                try:
                    database.insert_event_log(
                        event_type="WARNING",
                        event_key="PDF_TEXT_EXTRACTION_FAILED",
                        event_message=error_message,
                        sender=sender,
                        receiver=receiver,
                        event_datetime=datetime.now()
                    )
                except Exception as log_error:
                    logger.error(f"Failed to insert PDF extraction event log: {log_error}")
            return None, rotated_path

    def save_as_markdown(self, result, pdf_name: str, output_dir: str = "output"):
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(pdf_name))[0]
        output_path = os.path.join(output_dir, f"{base_name}_tesseract.md")

        lines = [f"# OCR Result: {base_name}\n"]
        lines.append(f"**Extracted using:** Tesseract OCR\n")
        lines.append(f"**Total pages:** {len(result)}\n\n---\n")

        for page in result:
            page_num = page["page_number"]
            source = page["source"]
            words = page["words"]
            lines.append(f"\n## Page {page_num}\n")
            lines.append(f"*Source: {source} | Words: {len(words)}*\n\n")

            if words:
                current_line_words = []
                last_top = words[0]["top"]
                line_threshold = (words[0]["bottom"] - words[0]["top"]) * 0.5

                for word in words:
                    if abs(word["top"] - last_top) > line_threshold:
                        lines.append(" ".join(current_line_words) + "\n")
                        current_line_words = []
                        last_top = word["top"]
                    current_line_words.append(word["text"])

                if current_line_words:
                    lines.append(" ".join(current_line_words) + "\n")
            else:
                lines.append("*No text extracted from this page.*\n")

        with open(output_path, "w", encoding="utf-8") as f:
            f.writelines(lines)

        logger.info(f"Markdown saved to: {output_path}")
        return output_path


if __name__ == "__main__":
    pdf_path = r"test pdfs\RuhaniUPSC-2023Rank-5MGP-Answer-Copy-GS-Paper-2-5.pdf"

    extractor = PDFTextExtractor(
        tesseract_cmd=r'C:\Users\ASUS\AppData\Local\Programs\Tesseract-OCR\tesseract.exe'
    )

    print("Extracting text from PDF...")
    result, rotated_path = extractor.extract_text_for_gpt_and_structure(pdf_path)

    if result:
        print(f"Successfully extracted {len(result)} page(s)")
        for page in result:
            print(f"  Page {page['page_number']}: {len(page['words'])} words (source: {page['source']})")

        md_path = extractor.save_as_markdown(result, pdf_path)
        print(f"Markdown saved to: {md_path}")
    else:
        print("Extraction failed.")
