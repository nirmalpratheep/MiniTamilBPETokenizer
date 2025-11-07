from pdf2image import convert_from_path
import pytesseract
import os

# Configure Tesseract path (Windows default location)
tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# Allow override via environment variable if needed
if os.getenv('TESSERACT_CMD'):
    tesseract_cmd = os.getenv('TESSERACT_CMD')

pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

# Configure TESSDATA_PREFIX (location of language data files)
tessdata_dir = r"C:\Program Files\Tesseract-OCR\tessdata"
# Allow override via environment variable if needed
if os.getenv('TESSDATA_PREFIX'):
    tessdata_dir = os.getenv('TESSDATA_PREFIX')
else:
    # Set it as environment variable for Tesseract to find
    os.environ['TESSDATA_PREFIX'] = tessdata_dir

# Verify Tamil language data exists
tam_data_file = os.path.join(tessdata_dir, 'tam.traineddata')
if not os.path.exists(tam_data_file):
    print(f"Warning: Tamil language data not found at {tam_data_file}")
    print("Please download tam.traineddata from:")
    print("https://github.com/tesseract-ocr/tessdata/raw/main/tam.traineddata")
    print(f"And place it in: {tessdata_dir}")
    print("\nTrying to continue anyway...")

# Configure Poppler path (required for pdf2image)
poppler_path = r"C:\Popler\poppler-25.07.0\Library\bin"
# Allow override via environment variable if needed
if os.getenv('POPPLER_PATH'):
    poppler_path = os.getenv('POPPLER_PATH')

pdf_path = r"corpus_data/project_madurai/pm0001.pdf"
output_txt = "ocr_tamil_output.txt"

# Convert PDF pages to images
pages = convert_from_path(pdf_path, dpi=300, poppler_path=poppler_path)

with open(output_txt, "w", encoding="utf-8") as out_file:
    for i, page in enumerate(pages):
        print(f"OCR on page {i+1}...")
        text = pytesseract.image_to_string(page, lang='tam')
        out_file.write(text + "\n\n")

print(f"OCR completed ✅ Output saved to {output_txt}")


