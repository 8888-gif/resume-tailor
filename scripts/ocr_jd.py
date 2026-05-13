"""
OCR JD extraction script.
Usage: python ocr_jd.py <image_path>
Output: Extracted text from the job posting image.
"""
import sys
import os

def ocr_with_cnocr(image_path):
    """Extract text using cnOCR (lightweight, CPU-friendly)."""
    try:
        from cnocr import CnOcr
        ocr = CnOcr()
        results = ocr.ocr(image_path)
        lines = []
        for block in results:
            line_text = ''.join([char['text'] for char in block])
            lines.append(line_text)
        return '\n'.join(lines)
    except ImportError:
        return None

def ocr_with_paddleocr(image_path):
    """Extract text using PaddleOCR (heavier but more accurate)."""
    try:
        from paddleocr import PaddleOCR
        ocr = PaddleOCR(lang='ch')
        result = ocr.ocr(image_path)
        if result and result[0]:
            return '\n'.join([line[1][0] for line in result[0]])
    except ImportError:
        return None
    return None

def main():
    if len(sys.argv) < 2:
        print("Usage: python ocr_jd.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"File not found: {image_path}")
        sys.exit(1)

    # Try cnOCR first (lighter)
    text = ocr_with_cnocr(image_path)
    if not text:
        # Fallback to PaddleOCR
        text = ocr_with_paddleocr(image_path)

    if text:
        print(text)
    else:
        print("OCR failed. Install cnocr: pip install cnocr onnxruntime")

if __name__ == '__main__':
    main()
