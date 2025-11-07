# Tamil Language BPE Tokenizer

A BPE (Byte Pair Encoding) tokenizer for Tamil language, with corpus data collection from multiple sources.

## Corpus Data Collection

The `collect_corpus_data.py` script collects Tamil text data from multiple sources:

1. **Project Madurai**: Downloads and extracts text from PDF files containing classical Tamil literature
2. **Tamil Wikipedia**: Processes Wikipedia XML dumps to extract article text
3. **Hugging Face Datasets**: 
   - OSCAR-2201 (Tamil language subset)
   - PAARI-Tamil-TTS dataset

### Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Or using the project configuration:

```bash
pip install -e .
```

### Hugging Face Authentication

For accessing Hugging Face datasets (OSCAR-2201), you'll need to set up authentication:

**Option 1: Using .env file (Recommended)**

1. Get your Hugging Face token from https://huggingface.co/settings/tokens
2. Create a `.env` file in the project root:
   ```bash
   HF_TOKEN=your_token_here
   ```
   Or alternatively:
   ```bash
   HUGGING_FACE_HUB_TOKEN=your_token_here
   ```
3. The script will automatically load the token from the `.env` file

**Option 2: Environment variable**

Set it as an environment variable:
```bash
export HF_TOKEN=your_token_here
```
Or on Windows:
```powershell
$env:HF_TOKEN="your_token_here"
```

**Option 3: Hugging Face CLI**

Login using the Hugging Face CLI:
```bash
huggingface-cli login
```

> **Note:** The `.env` file is automatically ignored by git (see `.gitignore`) to keep your token secure.

### Usage

Run the corpus collection script:

```bash
python collect_corpus_data.py
```

The script will:
- Create a `corpus_data` directory with organized subdirectories
- Download and process PDFs from Project Madurai
- Process Wikipedia dumps
- Download and process Hugging Face datasets
- Log all operations with timing information to `corpus_collection.log`

### Output Structure

```
corpus_data/
├── project_madurai/
│   ├── pm0001.txt
│   ├── pm0002.txt
│   └── ...
├── wikipedia/
│   ├── tawiki-latest-pages-articles.txt
│   └── ...
└── huggingface/
    ├── oscar_2201_tamil.txt
    └── paari_tamil_tts.txt
```

### Logging

The script provides detailed logging:
- Progress information for each data source
- Timing information for each operation
- Error messages and warnings
- Summary statistics

Logs are written to both:
- Console (stdout)
- File: `corpus_collection.log`

### WikiExtractor Setup (for Wikipedia dumps)

The script uses WikiExtractor for better Wikipedia dump processing. To set it up:

```bash
git clone https://github.com/attardi/wikiextractor.git
```

The script will automatically detect WikiExtractor if it's in:
- `wikiextractor/wikiextractor/WikiExtractor.py` (nested structure - most common)
- `wikiextractor/WikiExtractor.py` (direct structure)
- `../wikiextractor/wikiextractor/WikiExtractor.py` (parent directory nested)
- `../wikiextractor/WikiExtractor.py` (parent directory direct)
- `./WikiExtractor.py` (current directory)

Or specify the path when creating the collector:
```python
collector = CorpusCollector(
    output_dir="corpus_data",
    wikiextractor_path="C:/Users/ssuga/nirmalp/wikiextractor/wikiextractor/WikiExtractor.py"
)
```

### Notes

- The script uses WikiExtractor for Wikipedia dump processing (more efficient than manual parsing)
- OSCAR-2201 dataset collection is limited to 100,000 documents by default (adjustable in code)
- PDF extraction may take time depending on file sizes
- Ensure you have sufficient disk space for downloaded data
- Wikipedia dumps are large - ensure adequate disk space (several GB)

