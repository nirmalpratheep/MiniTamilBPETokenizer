"""
Corpus Data Collection Script for Tamil Language BPE Tokenizer

This script collects Tamil text data from multiple sources:
1. Project Madurai PDF files
2. Tamil Wikipedia dumps
3. Hugging Face datasets (OSCAR-2201 and PAARI-Tamil-TTS)
"""

import os
import re
import gzip
import time
import json
import logging
import requests
import xml.etree.ElementTree as ET
import subprocess
import shutil
from pathlib import Path
from typing import List, Dict, Iterator, Tuple, Set
from urllib.parse import urljoin, urlparse
from io import BytesIO
from multiprocessing import Pool, cpu_count
from functools import partial

try:
    from dotenv import load_dotenv
    load_dotenv()  # Load environment variables from .env file
except ImportError:
    print("python-dotenv not installed. Install with: pip install python-dotenv")
    print("Continuing without .env file support...")

try:
    from bs4 import BeautifulSoup
except ImportError:
    print("BeautifulSoup4 not installed. Install with: pip install beautifulsoup4")
    raise

try:
    import pdfplumber
except ImportError:
    pdfplumber = None
    print("pdfplumber not installed. Install with: pip install pdfplumber")
    print("pdfplumber is required for proper Tamil Unicode text extraction from PDFs.")
    raise

# OCR support for image-based or corrupted PDFs
try:
    import pytesseract
    from pdf2image import convert_from_path
    OCR_AVAILABLE = True
    
    # Configure Tesseract path (Windows default location)
    tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.getenv('TESSERACT_CMD'):
        tesseract_cmd = os.getenv('TESSERACT_CMD')
    
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    
    # Configure TESSDATA_PREFIX (location of language data files)
    tessdata_dir = r"C:\Program Files\Tesseract-OCR\tessdata"
    if os.getenv('TESSDATA_PREFIX'):
        tessdata_dir = os.getenv('TESSDATA_PREFIX')
    else:
        # Set it as environment variable for Tesseract to find
        os.environ['TESSDATA_PREFIX'] = tessdata_dir
    
    # Configure Poppler path (required for pdf2image)
    poppler_path = r"C:\Popler\poppler-25.07.0\Library\bin"
    if os.getenv('POPPLER_PATH'):
        poppler_path = os.getenv('POPPLER_PATH')
    
    # Verify Tamil language data exists (will check after logger is initialized)
    tam_data_file_path = os.path.join(tessdata_dir, 'tam.traineddata')
    
except ImportError:
    OCR_AVAILABLE = False
    pytesseract = None
    convert_from_path = None
    poppler_path = None
    tessdata_dir = None
    tam_data_file_path = None

try:
    from datasets import load_dataset
except ImportError:
    print("datasets not installed. Install with: pip install datasets")
    raise


# Configure logging with UTF-8 encoding for file handler
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('corpus_collection.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Verify Tamil language data exists (after logger is initialized)
if OCR_AVAILABLE and tam_data_file_path and not os.path.exists(tam_data_file_path):
    logger.warning(f"Tamil language data not found at {tam_data_file_path}")
    logger.warning("Please download tam.traineddata from:")
    logger.warning("https://github.com/tesseract-ocr/tessdata/raw/main/tam.traineddata")
    logger.warning(f"And place it in: {tessdata_dir}")
elif not OCR_AVAILABLE:
    logger.warning("pytesseract or pdf2image not installed. OCR fallback will not be available.")
    logger.warning("Install with: pip install pytesseract pdf2image")
    logger.warning("Also install Tesseract OCR: https://github.com/tesseract-ocr/tesseract")

# Set console encoding to UTF-8 if possible (for Windows)
import sys
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except (AttributeError, ValueError):
        # Fallback: use ASCII-safe logging
        pass


# Standalone functions for parallel processing (must be at module level for pickling)
def _is_valid_tamil_text_worker(text: str) -> bool:
    """Worker version of text validation"""
    if not text or len(text.strip()) < 10:
        return False
    
    control_chars = sum(1 for c in text if ord(c) < 32 and c not in '\n\r\t')
    if control_chars > len(text) * 0.1:
        return False
    
    if re.search(r'/g\d+', text):
        return False
    
    if text.count('\ufffd') > len(text) * 0.1:
        return False
    
    latin1_corrupt_chars = sum(1 for c in text if c in '«¬§¨¸¹º»¼½¾¿ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖ×ØÙÚÛÜÝÞßàáâãäåæçèéêëìíîïðñòóôõö÷øùúûüýþÿ')
    if latin1_corrupt_chars > len(text) * 0.2:
        return False
    
    printable = sum(1 for c in text if c.isprintable() or c.isspace())
    if printable < len(text) * 0.8:
        return False
    
    return True


def _clean_text_worker(text: str) -> str:
    """Worker version of text cleaning"""
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f]', '', text)
    text = re.sub(r'\f', '\n', text)
    return text.strip()


def _process_pdf_worker(args):
    """Worker function for parallel PDF processing"""
    idx, pdf_url, output_dir_str, use_ocr_flag, poppler_path_val = args
    from pathlib import Path
    from io import BytesIO
    
    output_dir = Path(output_dir_str)
    
    try:
        # Check if file already exists BEFORE processing (resume mode)
        filename = Path(urlparse(pdf_url).path).name.replace('.pdf', '.txt')
        output_file = output_dir / filename
        
        if output_file.exists() and output_file.stat().st_size >= 100:
            return (idx, pdf_url, (True, f"Skipped (already exists, {output_file.stat().st_size} bytes)"))
        
        pdf_start = time.time()
        
        # Download PDF
        pdf_response = requests.get(pdf_url, timeout=60)
        pdf_response.raise_for_status()
        
        # Extract text from PDF using pdfplumber
        pdf_file = BytesIO(pdf_response.content)
        text_content = []
        
        # Try pdfplumber first
        with pdfplumber.open(pdf_file) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                try:
                    text = None
                    text = page.extract_text()
                    
                    if not text or not text.strip() or not _is_valid_tamil_text_worker(text):
                        try:
                            layout_text = page.extract_text(layout=True)
                            if layout_text and layout_text.strip() and _is_valid_tamil_text_worker(layout_text):
                                text = layout_text
                        except Exception:
                            pass
                    
                    if not text or not text.strip() or not _is_valid_tamil_text_worker(text):
                        try:
                            words = page.extract_words()
                            if words:
                                word_text = ' '.join([w.get('text', '') for w in words if w.get('text')])
                                if word_text and _is_valid_tamil_text_worker(word_text):
                                    text = word_text
                        except Exception:
                            pass
                    
                    if text and text.strip():
                        text = _clean_text_worker(text)
                        if text and _is_valid_tamil_text_worker(text):
                            text_content.append(text)
                except Exception:
                    pass
        
        # If pdfplumber extraction failed, try OCR
        if not text_content and use_ocr_flag and OCR_AVAILABLE:
            try:
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                    tmp_file.write(pdf_response.content)
                    tmp_path = tmp_file.name
                
                try:
                    pages = convert_from_path(tmp_path, dpi=300, poppler_path=poppler_path_val)
                    for page in pages:
                        try:
                            text = pytesseract.image_to_string(page, lang='tam')
                            if text and text.strip():
                                text = _clean_text_worker(text)
                                if text and _is_valid_tamil_text_worker(text):
                                    text_content.append(text)
                        except Exception:
                            pass
                finally:
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass
            except Exception:
                pass
        
        if text_content:
            # output_file already defined at the start of function
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write('\n\n'.join(text_content))
            
            pdf_time = time.time() - pdf_start
            return (idx, pdf_url, (True, f"Extracted {len(text_content)} pages in {pdf_time:.2f}s"))
        else:
            return (idx, pdf_url, (False, "No text extracted from PDF"))
            
    except Exception as e:
        return (idx, pdf_url, (False, f"Error processing: {e}"))


class CorpusCollector:
    """Main class for collecting corpus data from various sources"""
    
    def __init__(self, output_dir: str = "corpus_data", use_ocr: bool = True, max_workers: int = None, resume: bool = True, wikiextractor_path: str = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.project_madurai_base = "https://www.projectmadurai.org"
        self.wikimedia_base = "https://dumps.wikimedia.org/tawiki/latest/"
        self.use_ocr = use_ocr and OCR_AVAILABLE
        self.resume = resume  # Enable resume from previous run
        # Determine number of workers (use CPU count if not specified)
        self.max_workers = max_workers if max_workers else cpu_count()
        
        # WikiExtractor path
        if wikiextractor_path:
            self.wikiextractor_path = Path(wikiextractor_path)
        else:
            # Check common locations (including nested wikiextractor/wikiextractor structure)
            possible_paths = [
                Path("wikiextractor/wikiextractor/WikiExtractor.py"),  # Nested structure
                Path("wikiextractor/WikiExtractor.py"),  # Direct structure
                Path("../wikiextractor/wikiextractor/WikiExtractor.py"),  # Parent nested
                Path("../wikiextractor/WikiExtractor.py"),  # Parent direct
                Path("./WikiExtractor.py"),  # Current directory
                Path("C:/Users/ssuga/nirmalp/wikiextractor/wikiextractor/WikiExtractor.py"),  # User's specific path
            ]
            self.wikiextractor_path = None
            for path in possible_paths:
                if path.exists():
                    self.wikiextractor_path = path.resolve()  # Use absolute path
                    break
        
        # Tracking file for processed items
        self.tracking_file = self.output_dir / ".processed_files.json"
        self.processed_files: Dict[str, Dict] = self._load_tracking()
        
        logger.info(f"Using {self.max_workers} worker(s) for parallel processing")
        if self.resume:
            logger.info("Resume mode enabled: will skip already processed files")
            logger.info(f"Tracking {len(self.processed_files)} already processed files")
        
        if self.wikiextractor_path:
            logger.info(f"WikiExtractor found at: {self.wikiextractor_path}")
        else:
            logger.warning("WikiExtractor not found. Install with: git clone https://github.com/attardi/wikiextractor.git")
            logger.warning("Or set wikiextractor_path parameter")
    
    def _load_tracking(self) -> Dict[str, Dict]:
        """Load tracking information from JSON file"""
        if self.tracking_file.exists():
            try:
                with open(self.tracking_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Error loading tracking file: {e}")
                return {}
        return {}
    
    def _save_tracking(self):
        """Save tracking information to JSON file (immediate save)"""
        self._save_tracking_batch()
    
    def _save_tracking_batch(self):
        """Save tracking information to JSON file (batch operation - more efficient)"""
        try:
            with open(self.tracking_file, 'w', encoding='utf-8') as f:
                json.dump(self.processed_files, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"Error saving tracking file: {e}")
    
    def _mark_as_processed(self, source_url: str, output_file: Path, metadata: Dict = None):
        """Mark a file as processed in tracking (doesn't save immediately - use batch save)"""
        if metadata is None:
            metadata = {}
        
        self.processed_files[source_url] = {
            'output_file': str(output_file),
            'processed_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'file_size': output_file.stat().st_size if output_file.exists() else 0,
            **metadata
        }
        # Don't save immediately - batch saves are more efficient
    
    def _is_processed(self, source_url: str, output_file: Path = None, min_size: int = 100) -> bool:
        """Check if a file has been processed"""
        if not self.resume:
            return False
        
        # Check tracking file first
        if source_url in self.processed_files:
            tracked_info = self.processed_files[source_url]
            tracked_file = Path(tracked_info.get('output_file', ''))
            
            # Verify the tracked file still exists and has content
            if tracked_file.exists() and tracked_file.stat().st_size >= min_size:
                return True
            else:
                # File was tracked but doesn't exist or is incomplete - remove from tracking
                del self.processed_files[source_url]
                self._save_tracking()
        
        # Fallback: check if output file exists (for backward compatibility)
        if output_file and output_file.exists():
            if output_file.stat().st_size >= min_size:
                # File exists but not in tracking - add it
                self._mark_as_processed(source_url, output_file)
                return True
            else:
                # File exists but is too small, might be incomplete - remove it
                try:
                    output_file.unlink()
                    logger.info(f"Removed incomplete file: {output_file}")
                except Exception:
                    pass
        
        return False
    
    def add_files_to_process(self, file_urls: List[str], source_type: str = "custom"):
        """Add additional files to be processed (returns list of new files not yet processed)"""
        new_files = []
        for url in file_urls:
            if url not in self.processed_files:
                new_files.append(url)
                logger.info(f"  Added new file: {url}")
            else:
                logger.info(f"  Skipped (already processed): {url}")
        return new_files
    
    def get_processed_files(self) -> Dict[str, Dict]:
        """Get dictionary of all processed files"""
        return self.processed_files.copy()
    
    def get_processed_count(self) -> int:
        """Get count of processed files"""
        return len(self.processed_files)
    
    def _should_skip_file(self, output_file: Path, min_size: int = 100) -> bool:
        """Check if file should be skipped (already exists and has content)"""
        if not self.resume:
            return False
        
        if output_file.exists():
            # Check if file has meaningful content (at least min_size bytes)
            if output_file.stat().st_size >= min_size:
                return True
            else:
                # File exists but is too small, might be incomplete - remove it
                try:
                    output_file.unlink()
                    logger.info(f"Removed incomplete file: {output_file}")
                except Exception:
                    pass
        
        return False
    
    def _is_valid_tamil_text(self, text: str) -> bool:
        """Check if text appears to be valid Tamil/Unicode text (not corrupted)"""
        if not text or len(text.strip()) < 10:
            return False
        
        # Check for obvious corruption patterns
        # Too many control characters or non-printable chars
        control_chars = sum(1 for c in text if ord(c) < 32 and c not in '\n\r\t')
        if control_chars > len(text) * 0.1:  # More than 10% control chars
            return False
        
        # Check for patterns like "/g8100" which suggest encoding issues
        if re.search(r'/g\d+', text):
            return False
        
        # Check for too many replacement characters ()
        if text.count('\ufffd') > len(text) * 0.1:
            return False
        
        # Check for corrupted encoding patterns (like "«ì¸¨Ã", "¬÷ôÀ÷")
        # These are Latin-1 characters that look like corrupted Tamil
        latin1_corruption_pattern = re.search(r'[«¬§¨¸¹º»¼½¾¿ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏ]', text)
        if latin1_corruption_pattern:
            # Count how many such characters
            latin1_corrupt_chars = sum(1 for c in text if c in '«¬§¨¸¹º»¼½¾¿ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖ×ØÙÚÛÜÝÞßàáâãäåæçèéêëìíîïðñòóôõö÷øùúûüýþÿ')
            if latin1_corrupt_chars > len(text) * 0.2:  # More than 20% corrupted chars
                return False
        
        # Check if text contains actual Tamil Unicode characters (U+0B80 to U+0BFF)
        tamil_unicode_range = range(0x0B80, 0x0BFF + 1)
        tamil_chars = sum(1 for c in text if ord(c) in tamil_unicode_range)
        
        # Also check for common Tamil characters in extended ranges
        # Tamil Supplement (U+11FC0 to U+11FFF) and other Tamil blocks
        extended_tamil = sum(1 for c in text if 0x11FC0 <= ord(c) <= 0x11FFF)
        
        total_tamil_chars = tamil_chars + extended_tamil
        
        # If there are Tamil characters, they should be a significant portion
        # If no Tamil chars but text exists, might be English/other language (allow it)
        if total_tamil_chars > 0:
            # If we have Tamil chars, they should be at least 10% of non-space chars
            non_space_chars = sum(1 for c in text if not c.isspace())
            if non_space_chars > 0 and (total_tamil_chars / non_space_chars) < 0.1:
                # Has Tamil but very few - might be mixed or corrupted
                pass  # Allow it for now
        
        # Text should have some printable characters
        printable = sum(1 for c in text if c.isprintable() or c.isspace())
        if printable < len(text) * 0.8:  # Less than 80% printable
            return False
        
        return True
    
    def _clean_text(self, text: str) -> str:
        """Clean extracted text from PDFs"""
        if not text:
            return ""
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove control characters (keep newlines, tabs, carriage returns)
        text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f]', '', text)
        
        # Remove common PDF artifacts
        text = re.sub(r'\f', '\n', text)  # Form feed to newline
        
        return text.strip()
    
    def _extract_text_with_ocr(self, pdf_content: bytes, pdf_url: str) -> List[str]:
        """Extract text from PDF using OCR (fallback method)"""
        if not self.use_ocr:
            return []
        
        text_content = []
        try:
            # Save PDF temporarily for pdf2image
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                tmp_file.write(pdf_content)
                tmp_path = tmp_file.name
            
            try:
                # Convert PDF pages to images
                pages = convert_from_path(tmp_path, dpi=300, poppler_path=poppler_path)
                
                for page_num, page in enumerate(pages, 1):
                    try:
                        # Perform OCR with Tamil language
                        text = pytesseract.image_to_string(page, lang='tam')
                        if text and text.strip():
                            text = self._clean_text(text)
                            if text and self._is_valid_tamil_text(text):
                                text_content.append(text)
                    except Exception as e:
                        logger.warning(f"OCR error on page {page_num} of {pdf_url}: {e}")
            finally:
                # Clean up temporary file
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass
                    
        except Exception as e:
            logger.warning(f"OCR extraction failed for {pdf_url}: {e}")
        
        return text_content
    
    def _process_single_pdf(self, pdf_url: str, output_dir: Path) -> Tuple[bool, str]:
        """Process a single PDF file - returns (success, message)"""
        try:
            pdf_start = time.time()
            
            # Download PDF
            pdf_response = requests.get(pdf_url, timeout=60)
            pdf_response.raise_for_status()
            
            # Extract text from PDF using pdfplumber
            pdf_file = BytesIO(pdf_response.content)
            text_content = []
            
            # Try pdfplumber first
            with pdfplumber.open(pdf_file) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    try:
                        # Try multiple extraction methods
                        text = None
                        
                        # Method 1: Standard text extraction
                        text = page.extract_text()
                        
                        # Method 2: If standard extraction fails or looks corrupted, try layout extraction
                        if not text or not text.strip() or not self._is_valid_tamil_text(text):
                            try:
                                layout_text = page.extract_text(layout=True)
                                if layout_text and layout_text.strip():
                                    if self._is_valid_tamil_text(layout_text):
                                        text = layout_text
                            except Exception:
                                pass
                        
                        # Method 3: Try extracting words and joining
                        if not text or not text.strip() or not self._is_valid_tamil_text(text):
                            try:
                                words = page.extract_words()
                                if words:
                                    word_text = ' '.join([w.get('text', '') for w in words if w.get('text')])
                                    if word_text and self._is_valid_tamil_text(word_text):
                                        text = word_text
                            except Exception:
                                pass
                        
                        if text and text.strip():
                            text = self._clean_text(text)
                            if text and self._is_valid_tamil_text(text):
                                text_content.append(text)
                    except Exception as e:
                        logger.warning(f"Error extracting text from page {page_num}: {e}")
            
            # If pdfplumber extraction failed or produced no valid text, try OCR
            if not text_content and self.use_ocr:
                logger.info(f"  Trying OCR for {pdf_url}...")
                ocr_text = self._extract_text_with_ocr(pdf_response.content, pdf_url)
                if ocr_text:
                    text_content = ocr_text
                    logger.info(f"  OCR extracted {len(ocr_text)} pages")
            
            if text_content:
                # Save extracted text
                filename = Path(urlparse(pdf_url).path).name.replace('.pdf', '.txt')
                output_file = output_dir / filename
                
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write('\n\n'.join(text_content))
                
                pdf_time = time.time() - pdf_start
                return (True, f"Extracted {len(text_content)} pages in {pdf_time:.2f}s")
            else:
                return (False, "No text extracted from PDF")
                
        except Exception as e:
            return (False, f"Error processing: {e}")
        
    def process_custom_files(self, file_urls: List[str], output_subdir: str = "custom"):
        """Process a list of custom file URLs (PDFs or HTML)"""
        logger.info(f"\nProcessing {len(file_urls)} custom files...")
        start_time = time.time()
        
        # Create output directory
        custom_output_dir = self.output_dir / output_subdir
        custom_output_dir.mkdir(exist_ok=True)
        
        # Filter out already processed files
        files_to_process = []
        for url in file_urls:
            if self._is_processed(url):
                logger.info(f"[SKIP] Already processed: {url}")
            else:
                files_to_process.append(url)
        
        if not files_to_process:
            logger.info("All custom files have already been processed")
            return
        
        successful = 0
        failed = 0
        
        # Determine file type and process accordingly
        for url in files_to_process:
            try:
                if url.endswith('.pdf'):
                    # Process as PDF
                    filename = Path(urlparse(url).path).name.replace('.pdf', '.txt')
                    output_file = custom_output_dir / filename
                    
                    if self._is_processed(url, output_file):
                        logger.info(f"[SKIP] Already processed: {url}")
                        successful += 1
                        continue
                    
                    # Download and process PDF
                    pdf_response = requests.get(url, timeout=60)
                    pdf_response.raise_for_status()
                    
                    pdf_file = BytesIO(pdf_response.content)
                    text_content = []
                    
                    with pdfplumber.open(pdf_file) as pdf:
                        for page in pdf.pages:
                            try:
                                text = page.extract_text()
                                if text and text.strip():
                                    text = self._clean_text(text)
                                    if text and self._is_valid_tamil_text(text):
                                        text_content.append(text)
                            except Exception:
                                pass
                    
                    # Try OCR if needed
                    if not text_content and self.use_ocr:
                        ocr_text = self._extract_text_with_ocr(pdf_response.content, url)
                        if ocr_text:
                            text_content = ocr_text
                    
                    if text_content:
                        with open(output_file, 'w', encoding='utf-8') as f:
                            f.write('\n\n'.join(text_content))
                        self._mark_as_processed(url, output_file, {'source': 'custom_pdf'})
                        logger.info(f"[OK] Processed: {url}")
                        successful += 1
                    else:
                        logger.warning(f"[FAIL] No text extracted: {url}")
                        failed += 1
                        
                elif url.endswith('.html') or 'html' in url.lower():
                    # Process as HTML
                    filename = Path(urlparse(url).path).name.replace('.html', '.txt')
                    if not filename.endswith('.txt'):
                        filename = filename + '.txt'
                    output_file = custom_output_dir / filename
                    
                    if self._is_processed(url, output_file):
                        logger.info(f"[SKIP] Already processed: {url}")
                        successful += 1
                        continue
                    
                    html_response = requests.get(url, timeout=60)
                    html_response.raise_for_status()
                    html_response.encoding = 'utf-8'
                    
                    html_soup = BeautifulSoup(html_response.text, 'html.parser')
                    for script in html_soup(["script", "style"]):
                        script.decompose()
                    
                    text = html_soup.get_text(separator='\n', strip=True)
                    if text and text.strip():
                        text = self._clean_text(text)
                        if text and self._is_valid_tamil_text(text):
                            with open(output_file, 'w', encoding='utf-8') as f:
                                f.write(text)
                            self._mark_as_processed(url, output_file, {'source': 'custom_html'})
                            logger.info(f"[OK] Processed: {url}")
                            successful += 1
                        else:
                            logger.warning(f"[FAIL] Invalid text: {url}")
                            failed += 1
                    else:
                        logger.warning(f"[FAIL] No text extracted: {url}")
                        failed += 1
                else:
                    logger.warning(f"[FAIL] Unsupported file type: {url}")
                    failed += 1
                    
            except Exception as e:
                logger.error(f"[FAIL] Error processing {url}: {e}")
                failed += 1
        
        elapsed = time.time() - start_time
        logger.info(f"\nCustom files processing completed:")
        logger.info(f"  Successful: {successful}")
        logger.info(f"  Failed: {failed}")
        logger.info(f"  Total time: {elapsed:.2f}s ({elapsed/60:.2f} minutes)")
    
    def collect_all(self):
        """Collect data from all sources"""
        logger.info("=" * 80)
        logger.info("Starting corpus data collection")
        logger.info("=" * 80)
        
        total_start = time.time()
        
        # 1. Project Madurai PDFs
        logger.info("\n" + "=" * 80)
        logger.info("1. Collecting Project Madurai PDFs")
        logger.info("=" * 80)
        self.collect_project_madurai()
        
        # 2. Wikipedia dumps
        logger.info("\n" + "=" * 80)
        logger.info("2. Collecting Tamil Wikipedia dumps")
        logger.info("=" * 80)
        self.collect_wikipedia_dumps()
        
        # 3. Hugging Face datasets
        logger.info("\n" + "=" * 80)
        logger.info("3. Collecting Hugging Face datasets")
        logger.info("=" * 80)
        self.collect_huggingface_datasets()
        
        total_time = time.time() - total_start
        logger.info("\n" + "=" * 80)
        logger.info(f"Total collection time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        logger.info(f"Total processed files tracked: {self.get_processed_count()}")
        logger.info("=" * 80)
    
    def collect_project_madurai(self):
        """Collect PDFs from Project Madurai website"""
        start_time = time.time()
        
        try:
            # Fetch the works page
            logger.info(f"Fetching Project Madurai works page...")
            response = requests.get(
                "https://www.projectmadurai.org/pmworks.html",
                timeout=30
            )
            response.raise_for_status()
            
            # Parse HTML
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find all PDF links and Unicode HTML links (prefer HTML for better encoding)
            pdf_links = []
            html_links = []  # Unicode HTML versions are preferred
            
            for link in soup.find_all('a', href=True):
                href = link['href']
                # Prefer Unicode HTML versions (pmuni*.html) over PDFs
                if 'pmuni' in href and href.endswith('.html'):
                    if href.startswith('/'):
                        full_url = urljoin(self.project_madurai_base, href)
                    elif href.startswith('http'):
                        full_url = href
                    else:
                        full_url = urljoin("https://www.projectmadurai.org/pmworks.html", href)
                    if full_url not in html_links:
                        html_links.append(full_url)
                elif href.endswith('.pdf'):
                    # Handle relative URLs
                    if href.startswith('/'):
                        full_url = urljoin(self.project_madurai_base, href)
                    elif href.startswith('http'):
                        full_url = href
                    else:
                        full_url = urljoin("https://www.projectmadurai.org/pmworks.html", href)
                    
                    if full_url not in pdf_links:
                        pdf_links.append(full_url)
            
            logger.info(f"Found {len(html_links)} Unicode HTML files (preferred)")
            logger.info(f"Found {len(pdf_links)} PDF files")
            
            # Create output directory for Project Madurai
            pm_output_dir = self.output_dir / "project_madurai"
            pm_output_dir.mkdir(exist_ok=True)
            
            # First, process Unicode HTML files (better encoding than PDFs)
            successful_html = 0
            failed_html = 0
            
            if html_links:
                # Optimized: Pre-check existing files
                logger.info(f"\nChecking {len(html_links)} HTML files for already processed ones...")
                check_start = time.time()
                
                # Get all existing .txt files in output directory (one-time scan)
                existing_html_files = {}
                if pm_output_dir.exists():
                    for txt_file in pm_output_dir.glob('*.txt'):
                        if txt_file.stat().st_size >= 100:
                            existing_html_files[txt_file.name] = txt_file
                
                # Filter HTML links
                html_links_to_process = []
                skipped_html_count = 0
                
                for html_url in html_links:
                    filename = Path(urlparse(html_url).path).name.replace('.html', '.txt')
                    
                    # Fast check: tracking first
                    if html_url in self.processed_files:
                        skipped_html_count += 1
                        continue
                    
                    # Fast check: file existence
                    if filename in existing_html_files:
                        output_file = existing_html_files[filename]
                        self._mark_as_processed(html_url, output_file, {'source': 'project_madurai_html'})
                        skipped_html_count += 1
                        continue
                    
                    html_links_to_process.append(html_url)
                
                check_time = time.time() - check_start
                if skipped_html_count > 0:
                    logger.info(f"Skipped {skipped_html_count} already processed HTML files (checked in {check_time:.2f}s)")
                
                if html_links_to_process:
                    logger.info(f"\nProcessing {len(html_links_to_process)} Unicode HTML files...")
                    for idx, html_url in enumerate(html_links_to_process, 1):
                        try:
                            logger.info(f"[HTML {idx}/{len(html_links_to_process)}] Processing: {html_url}")
                            html_start = time.time()
                            
                            # Download HTML
                            html_response = requests.get(html_url, timeout=60)
                            html_response.raise_for_status()
                            html_response.encoding = 'utf-8'  # Ensure UTF-8 encoding
                            
                            # Parse HTML and extract text
                            html_soup = BeautifulSoup(html_response.text, 'html.parser')
                            
                            # Remove script and style elements
                            for script in html_soup(["script", "style"]):
                                script.decompose()
                            
                            # Extract text
                            text = html_soup.get_text(separator='\n', strip=True)
                            
                            if text and text.strip():
                                text = self._clean_text(text)
                                if text and self._is_valid_tamil_text(text):
                                    # Save extracted text
                                    filename = Path(urlparse(html_url).path).name.replace('.html', '.txt')
                                    output_file = pm_output_dir / filename
                                    
                                    with open(output_file, 'w', encoding='utf-8') as f:
                                        f.write(text)
                                    
                                    # Mark as processed
                                    self._mark_as_processed(html_url, output_file, {'source': 'project_madurai_html'})
                                    
                                    html_time = time.time() - html_start
                                    logger.info(f"  [OK] Extracted text in {html_time:.2f}s")
                                    logger.info(f"  [OK] Saved to: {output_file}")
                                    successful_html += 1
                                else:
                                    logger.warning(f"  [FAIL] Extracted text appears corrupted")
                                    failed_html += 1
                            else:
                                logger.warning(f"  [FAIL] No text extracted from HTML")
                                failed_html += 1
                                
                        except Exception as e:
                            logger.error(f"  [FAIL] Error processing {html_url}: {e}")
                            failed_html += 1
                else:
                    logger.info("All HTML files have already been processed")
                
                # Batch save tracking updates
                if skipped_html_count > 0 or successful_html > 0:
                    self._save_tracking_batch()
                
                logger.info(f"\nHTML processing completed: {successful_html} successful, {failed_html} failed")
            
            # Download and extract text from PDFs (as fallback or for PDFs without HTML versions)
            successful = 0
            failed = 0
            
            if pdf_links:
                # Optimized: Load all existing files once for fast lookup
                logger.info(f"Checking {len(pdf_links)} PDF files for already processed ones...")
                check_start = time.time()
                
                # Get all existing .txt files in output directory (one-time scan)
                existing_files = {}
                if pm_output_dir.exists():
                    for txt_file in pm_output_dir.glob('*.txt'):
                        if txt_file.stat().st_size >= 100:  # Only consider files with content
                            existing_files[txt_file.name] = txt_file
                
                # Filter out already processed files (fast set lookup)
                pdf_links_to_process = []
                skipped_count = 0
                
                for url in pdf_links:
                    filename = Path(urlparse(url).path).name.replace('.pdf', '.txt')
                    
                    # Fast check: first check tracking (in-memory dict)
                    if url in self.processed_files:
                        skipped_count += 1
                        continue
                    
                    # Fast check: then check if file exists (set lookup)
                    if filename in existing_files:
                        # File exists but not in tracking - add to tracking
                        output_file = existing_files[filename]
                        self._mark_as_processed(url, output_file, {'source': 'project_madurai_pdf'})
                        skipped_count += 1
                        continue
                    
                    # File doesn't exist - needs processing
                    pdf_links_to_process.append(url)
                
                check_time = time.time() - check_start
                if skipped_count > 0:
                    logger.info(f"Skipped {skipped_count} already processed PDF files (checked in {check_time:.2f}s)")
                    # Batch save tracking updates
                    self._save_tracking_batch()
                else:
                    logger.info(f"All {len(pdf_links)} PDF files need processing (checked in {check_time:.2f}s)")
                
                if pdf_links_to_process:
                    logger.info(f"\nProcessing {len(pdf_links_to_process)} PDF files in parallel using {self.max_workers} worker(s)...")
                    
                    # Process PDFs in parallel
                    # Create tasks with all necessary data
                    pdf_tasks = [
                        (idx, url, str(pm_output_dir), self.use_ocr, poppler_path)
                        for idx, url in enumerate(pdf_links_to_process, 1)
                    ]
                    
                    with Pool(processes=self.max_workers) as pool:
                        # Process in parallel
                        results = pool.map(_process_pdf_worker, pdf_tasks)
                        
                        # Process results and mark as processed (batch update)
                        for idx, pdf_url, (success, message) in results:
                            if success:
                                filename = Path(urlparse(pdf_url).path).name.replace('.pdf', '.txt')
                                output_file = pm_output_dir / filename
                                # Mark as processed if file was successfully created
                                if output_file.exists() and output_file.stat().st_size >= 100:
                                    self._mark_as_processed(pdf_url, output_file, {'source': 'project_madurai_pdf'})
                                
                                logger.info(f"[{idx}/{len(pdf_links_to_process)}] [OK] {pdf_url}")
                                logger.info(f"  {message}")
                                successful += 1
                            else:
                                logger.warning(f"[{idx}/{len(pdf_links_to_process)}] [FAIL] {pdf_url}")
                                logger.warning(f"  {message}")
                                failed += 1
                        
                        # Batch save all tracking updates at once
                        if successful > 0:
                            self._save_tracking_batch()
                else:
                    logger.info("All PDF files have already been processed")
            
            elapsed = time.time() - start_time
            logger.info(f"\nProject Madurai collection completed:")
            logger.info(f"  Successful: {successful}")
            logger.info(f"  Failed: {failed}")
            logger.info(f"  Total time: {elapsed:.2f}s ({elapsed/60:.2f} minutes)")
            
        except Exception as e:
            logger.error(f"Error collecting Project Madurai data: {e}", exc_info=True)
    
    def _fix_wikiextractor_regex(self):
        """Fix WikiExtractor regex compatibility issue with Python 3.11+"""
        if not self.wikiextractor_path or not self.wikiextractor_path.exists():
            return False
        
        try:
            extract_file = self.wikiextractor_path.parent / "extract.py"
            if not extract_file.exists():
                return False
            
            # Read the file
            with open(extract_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Check if already fixed (has a comment marker)
            if "# Fixed for Python 3.11+" in content:
                return True
            
            # Fix the regex pattern around line 382
            # Pattern: ExtLinkBracketedRegex = re.compile(...)
            # The issue is flags not at the start of regex
            original_pattern = r'ExtLinkBracketedRegex = re\.compile\([^)]+\)'
            
            # Try to find and fix the problematic regex
            # Look for patterns with inline flags not at start
            import re as re_module
            lines = content.split('\n')
            fixed = False
            
            for i, line in enumerate(lines):
                # Look for ExtLinkBracketedRegex definition
                if 'ExtLinkBracketedRegex' in line and 're.compile' in line:
                    # Check if it has inline flags
                    if re_module.search(r'\([^)]*\([?][imsxau]', line):
                        # This line likely has the issue - we'll need to fix it manually
                        # For now, just add a comment that we tried
                        logger.warning(f"  Found potentially problematic regex at line {i+1} in extract.py")
                        logger.warning(f"  You may need to manually fix the regex pattern")
                        # Don't modify automatically - too risky
                        return False
            
            return False
        except Exception as e:
            logger.warning(f"  Could not check/fix WikiExtractor regex: {e}")
            return False
    
    def collect_wikipedia_dumps(self):
        """Collect and process Tamil Wikipedia dumps using WikiExtractor"""
        start_time = time.time()
        
        try:
            # Check if WikiExtractor is available
            if not self.wikiextractor_path or not self.wikiextractor_path.exists():
                logger.error("WikiExtractor not found!")
                logger.error("Please install it with: git clone https://github.com/attardi/wikiextractor.git")
                logger.error("Or set wikiextractor_path parameter when creating CorpusCollector")
                return
            
            # Try to fix regex compatibility issue
            logger.info("Checking WikiExtractor for Python 3.11+ compatibility...")
            if not self._fix_wikiextractor_regex():
                logger.warning("WikiExtractor may have Python 3.11+ compatibility issues")
                logger.warning("If you encounter regex errors, you may need to:")
                logger.warning("  1. Use Python 3.10 or earlier")
                logger.warning("  2. Manually fix wikiextractor/wikiextractor/extract.py line 382")
                logger.warning("     Move any inline regex flags (like (?i)) to the start of the pattern")
            
            # Fetch the dumps index page
            logger.info(f"Fetching Wikipedia dumps index...")
            response = requests.get(self.wikimedia_base, timeout=30)
            response.raise_for_status()
            
            # Parse HTML to find relevant dump files
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find XML dump files (pages-articles)
            dump_files = []
            for link in soup.find_all('a', href=True):
                href = link['href']
                # Look for pages-articles XML files
                if 'pages-articles' in href and (href.endswith('.xml.gz') or href.endswith('.xml')):
                    full_url = urljoin(self.wikimedia_base, href)
                    dump_files.append(full_url)
            
            logger.info(f"Found {len(dump_files)} Wikipedia dump files")
            
            # Create output directory
            wiki_output_dir = self.output_dir / "wikipedia"
            wiki_output_dir.mkdir(exist_ok=True)
            
            # Temporary directory for WikiExtractor output
            temp_extract_dir = self.output_dir / "wikipedia_temp"
            temp_extract_dir.mkdir(exist_ok=True)
            
            # Process each dump file
            for idx, dump_url in enumerate(dump_files[:3], 1):  # Limit to first 3 for now
                try:
                    logger.info(f"[{idx}/{min(len(dump_files), 3)}] Processing: {dump_url}")
                    dump_start = time.time()
                    
                    # Get dump filename
                    dump_filename = Path(urlparse(dump_url).path).name
                    output_filename = dump_filename.replace('.xml.gz', '').replace('.xml', '') + '.txt'
                    output_file = wiki_output_dir / output_filename
                    
                    # Check if already processed
                    if self._is_processed(dump_url, output_file, min_size=1000):
                        logger.info(f"  [SKIP] Already processed: {dump_url}")
                        continue
                    
                    # Download dump file
                    logger.info(f"  Downloading dump file...")
                    dump_file_path = temp_extract_dir / dump_filename
                    
                    if not dump_file_path.exists() or dump_file_path.stat().st_size < 1000:
                        with open(dump_file_path, 'wb') as f:
                            for chunk in requests.get(dump_url, stream=True, timeout=300).iter_content(chunk_size=8192):
                                if chunk:
                                    f.write(chunk)
                        logger.info(f"  Downloaded {dump_file_path.stat().st_size / (1024*1024):.2f} MB")
                    else:
                        logger.info(f"  Using existing dump file: {dump_file_path}")
                    
                    # Run WikiExtractor
                    logger.info(f"  Running WikiExtractor...")
                    extract_output_dir = temp_extract_dir / f"extracted_{idx}"
                    extract_output_dir.mkdir(exist_ok=True)
                    
                    # Get the parent directory of WikiExtractor.py (wikiextractor package directory)
                    wikiextractor_dir = self.wikiextractor_path.parent
                    wikiextractor_parent = wikiextractor_dir.parent
                    
                    # Run WikiExtractor as a module to handle relative imports correctly
                    # Structure: wikiextractor/wikiextractor/WikiExtractor.py
                    # So we run: python -m wikiextractor.WikiExtractor from the parent directory
                    cmd = [
                        'python', '-m',
                        'wikiextractor.WikiExtractor',
                        '-o', str(extract_output_dir),
                        '--no-templates',
                        '--processes', str(self.max_workers),
                        str(dump_file_path)
                    ]
                    
                    # Use the environment as-is (no need for PYTHONPATH when running as module)
                    env = os.environ.copy()
                    
                    logger.info(f"  Command: {' '.join(cmd)}")
                    logger.info(f"  Working directory: {wikiextractor_parent}")
                    
                    result = subprocess.run(
                        cmd,
                        cwd=str(wikiextractor_parent),  # Change to parent directory
                        env=env,  # Use modified environment
                        capture_output=True,
                        text=True,
                        timeout=3600  # 1 hour timeout
                    )
                    
                    if result.returncode != 0:
                        logger.error(f"  WikiExtractor failed with return code {result.returncode}")
                        if result.stderr:
                            logger.error(f"  Error output: {result.stderr[:1000]}")  # Limit error output
                        if result.stdout:
                            logger.error(f"  Standard output: {result.stdout[:500]}")
                        
                        # Check if it's the regex error - suggest workaround
                        if "global flags not at the start" in result.stderr or "re.error" in result.stderr:
                            logger.error("  This appears to be a WikiExtractor compatibility issue with Python 3.11+")
                            logger.error("  Possible solutions:")
                            logger.error("  1. Use Python 3.10 or earlier")
                            logger.error("  2. Update WikiExtractor to latest version")
                            logger.error("  3. Manually fix the regex in wikiextractor/extract.py line 382")
                        
                        continue
                    
                    # Collect extracted text files
                    logger.info(f"  Collecting extracted text...")
                    text_content = []
                    
                    # WikiExtractor creates subdirectories with text files
                    for text_file in extract_output_dir.rglob('wiki_*'):
                        if text_file.is_file():
                            try:
                                with open(text_file, 'r', encoding='utf-8', errors='ignore') as f:
                                    content = f.read().strip()
                                    if content and len(content) > 50:
                                        text_content.append(content)
                            except Exception as e:
                                logger.warning(f"  Error reading {text_file}: {e}")
                    
                    # Combine and save
                    if text_content:
                        logger.info(f"  Found {len(text_content)} extracted text files")
                        with open(output_file, 'w', encoding='utf-8') as f:
                            f.write('\n\n'.join(text_content))
                        
                        # Mark as processed
                        self._mark_as_processed(dump_url, output_file, {
                            'source': 'wikipedia',
                            'extracted_files': len(text_content)
                        })
                        
                        dump_time = time.time() - dump_start
                        logger.info(f"  [OK] Extracted and saved in {dump_time:.2f}s")
                        logger.info(f"  [OK] Saved to: {output_file}")
                        logger.info(f"  [OK] Total size: {output_file.stat().st_size / (1024*1024):.2f} MB")
                    else:
                        logger.warning(f"  [FAIL] No text extracted")
                    
                    # Clean up temporary files (optional - comment out to keep for debugging)
                    # try:
                    #     shutil.rmtree(extract_output_dir)
                    #     if dump_file_path.exists():
                    #         dump_file_path.unlink()
                    # except Exception:
                    #     pass
                    
                except subprocess.TimeoutExpired:
                    logger.error(f"  [FAIL] WikiExtractor timed out for {dump_url}")
                except Exception as e:
                    logger.error(f"  [FAIL] Error processing {dump_url}: {e}", exc_info=True)
            
            elapsed = time.time() - start_time
            logger.info(f"\nWikipedia collection completed in {elapsed:.2f}s ({elapsed/60:.2f} minutes)")
            
        except Exception as e:
            logger.error(f"Error collecting Wikipedia data: {e}", exc_info=True)
    
    def _extract_wiki_text(self, file_handle) -> List[str]:
        """Extract text from Wikipedia XML dump file handle"""
        articles = []
        current_text = []
        in_text = False
        
        try:
            for line in file_handle:
                if '<text' in line:
                    in_text = True
                    # Extract text content
                    text_match = re.search(r'<text[^>]*>(.*?)</text>', line, re.DOTALL)
                    if text_match:
                        text = text_match.group(1)
                        if text.strip() and len(text.strip()) > 50:  # Filter very short texts
                            articles.append(text.strip())
                elif '</text>' in line:
                    if current_text:
                        text = ''.join(current_text)
                        if text.strip() and len(text.strip()) > 50:
                            articles.append(text.strip())
                        current_text = []
                    in_text = False
                elif in_text:
                    # Clean wiki markup
                    line = re.sub(r'\[\[[^\]]+\|([^\]]+)\]\]', r'\1', line)  # Links
                    line = re.sub(r'\[\[([^\]]+)\]\]', r'\1', line)  # Simple links
                    line = re.sub(r'\{\{[^\}]+\}\}', '', line)  # Templates
                    line = re.sub(r'<[^>]+>', '', line)  # HTML tags
                    line = re.sub(r'={2,}', '', line)  # Headers
                    current_text.append(line)
                
                # Limit processing for memory efficiency
                if len(articles) >= 10000:
                    logger.info(f"  Processed 10000 articles, continuing...")
                    break
                    
        except Exception as e:
            logger.warning(f"Error during XML parsing: {e}")
        
        return articles
    
    def _extract_wiki_text_from_string(self, xml_content: bytes) -> List[str]:
        """Extract text from Wikipedia XML string"""
        try:
            root = ET.fromstring(xml_content)
            articles = []
            
            for page in root.findall('.//{http://www.mediawiki.org/xml/export-0.10/}page'):
                revision = page.find('.//{http://www.mediawiki.org/xml/export-0.10/}revision')
                if revision is not None:
                    text_elem = revision.find('.//{http://www.mediawiki.org/xml/export-0.10/}text')
                    if text_elem is not None and text_elem.text:
                        text = text_elem.text.strip()
                        if text and len(text) > 50:
                            # Basic cleaning
                            text = re.sub(r'\[\[[^\]]+\|([^\]]+)\]\]', r'\1', text)
                            text = re.sub(r'\[\[([^\]]+)\]\]', r'\1', text)
                            text = re.sub(r'\{\{[^\}]+\}\}', '', text)
                            articles.append(text)
                            
                            if len(articles) >= 10000:
                                break
                                
        except Exception as e:
            logger.warning(f"Error parsing XML: {e}")
        
        return articles
    
    def collect_huggingface_datasets(self):
        """Collect data from Hugging Face datasets"""
        start_time = time.time()
        
        # Create output directory
        hf_output_dir = self.output_dir / "huggingface"
        hf_output_dir.mkdir(exist_ok=True)
        
        # 1. OSCAR-2201 dataset
        try:
            logger.info("\nCollecting OSCAR-2201 dataset...")
            oscar_start = time.time()
            
            # Check for Hugging Face token
            hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
            if not hf_token:
                logger.warning("HF_TOKEN or HUGGING_FACE_HUB_TOKEN not found in environment.")
                logger.warning("You may need to set up Hugging Face authentication.")
                logger.warning("Get your token from: https://huggingface.co/settings/tokens")
                logger.warning("Or run: huggingface-cli login")
                use_auth = True  # Will try to use cached token
            else:
                use_auth = hf_token
            
            logger.info("Loading OSCAR-2201 dataset (this may take a while)...")
            dataset = load_dataset(
                "oscar-corpus/OSCAR-2201",
                use_auth_token=use_auth,
                language="ta",  # Tamil language code
                streaming=True,
                split="train"
            )
            
            oscar_output_file = hf_output_dir / "oscar_2201_tamil.txt"
            count = 0
            
            # Check if file already exists (resume mode) - append mode for streaming datasets
            file_mode = 'a' if self.resume and oscar_output_file.exists() and oscar_output_file.stat().st_size >= 1000 else 'w'
            if file_mode == 'a':
                # Count existing lines to resume from correct position
                with open(oscar_output_file, 'r', encoding='utf-8') as f:
                    count = len(f.readlines())
                logger.info(f"  Resuming from {count} existing documents in {oscar_output_file}")
            
            with open(oscar_output_file, file_mode, encoding='utf-8') as f:
                for doc in dataset:
                    if 'text' in doc and doc['text']:
                        f.write(doc['text'] + '\n\n')
                        count += 1
                        
                        if count % 1000 == 0:
                            logger.info(f"  Processed {count} documents...")
                        
                        # Limit for initial collection (remove this limit if you want all data)
                        if count >= 100000:
                            logger.info(f"  Reached limit of 100000 documents")
                            break
            
            oscar_time = time.time() - oscar_start
            logger.info(f"[OK] OSCAR-2201: Collected {count} documents in {oscar_time:.2f}s ({oscar_time/60:.2f} minutes)")
            logger.info(f"[OK] Saved to: {oscar_output_file}")
            
        except Exception as e:
            logger.error(f"Error collecting OSCAR-2201: {e}", exc_info=True)
            logger.info("Note: You may need to set up Hugging Face authentication token")
        
        # 2. PAARI-Tamil-TTS dataset
        try:
            logger.info("\nCollecting PAARI-Tamil-TTS dataset...")
            paari_start = time.time()
            
            logger.info("Loading PAARI-Tamil-TTS dataset...")
            dataset = load_dataset("keplersystems/PAARI-Tamil-TTS")
            
            paari_output_file = hf_output_dir / "paari_tamil_tts.txt"
            count = 0
            
            # Check if file already exists (resume mode)
            if self._should_skip_file(paari_output_file, min_size=1000):
                logger.info(f"  [SKIP] File already exists: {paari_output_file}")
            else:
                # Handle different dataset splits
                splits = dataset.keys() if hasattr(dataset, 'keys') else ['train']
                
                with open(paari_output_file, 'w', encoding='utf-8') as f:
                    for split_name in splits:
                        logger.info(f"  Processing split: {split_name}")
                        split_data = dataset[split_name]
                        
                        for item in split_data:
                            # Extract text from various possible fields
                            text = None
                            for field in ['text', 'transcription', 'sentence', 'content']:
                                if field in item and item[field]:
                                    text = item[field]
                                    break
                            
                            if text:
                                f.write(str(text) + '\n\n')
                                count += 1
                                
                                if count % 1000 == 0:
                                    logger.info(f"  Processed {count} items...")
            
            paari_time = time.time() - paari_start
            logger.info(f"[OK] PAARI-Tamil-TTS: Collected {count} items in {paari_time:.2f}s ({paari_time/60:.2f} minutes)")
            logger.info(f"[OK] Saved to: {paari_output_file}")
            
        except Exception as e:
            logger.error(f"Error collecting PAARI-Tamil-TTS: {e}", exc_info=True)
        
        elapsed = time.time() - start_time
        logger.info(f"\nHugging Face collection completed in {elapsed:.2f}s ({elapsed/60:.2f} minutes)")


def main():
    """Main entry point"""
    collector = CorpusCollector(output_dir="corpus_data")
    collector.collect_all()
    
    logger.info("\n" + "=" * 80)
    logger.info("Data collection complete! Check 'corpus_data' directory for results.")
    logger.info(f"Processed files tracked: {collector.get_processed_count()}")
    logger.info(f"Tracking file: {collector.tracking_file}")
    logger.info("\nTo add more files later, use:")
    logger.info("  collector = CorpusCollector(output_dir='corpus_data')")
    logger.info("  collector.process_custom_files(['url1', 'url2', ...])")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()

