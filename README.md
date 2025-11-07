# Tamil Language BPE Tokenizer

A Tamil-focused minBPE tokenizer, its Jupyter training workflow, a Gradio demo, and supporting corpus collector scripts.

![Tokenizer Demo](SamplePage.png)

## Table of Contents

- [Tokenizer Training Notebook](#tokenizer-training-notebook)
- [Gradio Web Demo (`app.py`)](#gradio-web-demo-apppy)
- [Corpus Data Collection](#corpus-data-collection)
- [Sample Interface](#sample-interface)

## Tokenizer Training Notebook

The notebook `TamilBPETokenizer.ipynb` provides a step-by-step pipeline:

1. Load and normalize the collected corpus (`corpus_data/`).
2. Inspect character statistics to confirm coverage.
3. Train a minBPE-style tokenizer (vocab size 5,000) with merges saved to `bpe_tokenizer_minbpe.json`.
4. Display merge examples, encode/decode round-trips, and compute **compression**.
5. Reload the saved tokenizer to verify persistence and repeat the tests.

**Compression interpretation:** the notebook reports `characters / tokens`. A ratio of `3.1`, for example, means each token represents ~3 Tamil characters on average. Higher values indicate better compaction.

Outputs:
- `bpe_tokenizer_minbpe.json` – tokenizer model (vocab, merges, id mapping)
- `bpe_tokenizer_minbpe_token_mapping.txt` – human-readable token ↔ id table

## Gradio Web Demo (`app.py`)

`app.py` exposes the trained tokenizer through a simple Gradio interface similar to [tiktokenizer.f2api.com](https://tiktokenizer.f2api.com/):

- Paste Tamil text → get tokens, token IDs, reconstructed text, and characters-per-token compression.
- Select an example from the dropdown and click **“🔄 Load Example”** to populate the input box.
- Click **“🔍 Tokenize”** (or press Enter) to refresh the outputs.

Launch locally:

```bash
python app.py
```

Deploy on Hugging Face Spaces by pushing `app.py` and `bpe_tokenizer_minbpe.json`; the Space automatically serves the Blocks UI.

## Sample Interface

![Tokenizer Demo](SamplePage.png)

## Corpus Data Collection

The `collect_corpus_data.py` script collects Tamil text data from multiple sources:

1. **Project Madurai**: Downloads PDFs and extracts text via pytesseract OCR (single-threaded, resume-aware)
2. **Tamil Wikipedia**: Processes XML dumps via WikiExtractor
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

- The script will:
  - Create a `corpus_data` directory with organized subdirectories
  - Download and OCR PDFs from Project Madurai (single-threaded, resume-aware)
  - Process Wikipedia dumps (requires WikiExtractor)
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
- Project Madurai PDFs are parsed via pytesseract OCR to ensure consistent Tamil Unicode output; expect longer runtimes per file
- Ensure you have sufficient disk space for downloaded data
- Wikipedia dumps are large - ensure adequate disk space (several GB)

## Tokenizer Training Notebook

The notebook `TamilBPETokenizer.ipynb` provides a step-by-step pipeline:

1. Load and normalize the collected corpus (`corpus_data/`).
2. Inspect character statistics to confirm coverage.
3. Train a minBPE-style tokenizer (vocab size 5,000) with merges saved to `bpe_tokenizer_minbpe.json`.
4. Display merge examples, encode/decode round-trips, and compute **compression**.
5. Reload the saved tokenizer to verify persistence and repeat the tests.

**Compression interpretation:** the notebook reports `characters / tokens`. A ratio of `3.1`, for example, means each token represents ~3 Tamil characters on average. Higher values indicate better compaction.

Outputs:
- `bpe_tokenizer_minbpe.json` – tokenizer model (vocab, merges, id mapping)
- `bpe_tokenizer_minbpe_token_mapping.txt` – human-readable token ↔ id table

## Gradio Web Demo (`app.py`)

`app.py` exposes the trained tokenizer through a simple Gradio interface similar to [tiktokenizer.f2api.com](https://tiktokenizer.f2api.com/):

- Paste Tamil text → get tokens, token IDs, reconstructed text, and characters-per-token compression.
- Select an example from the dropdown and click **“🔄 Load Example”** to populate the input box.
- Click **“🔍 Tokenize”** (or press Enter) to refresh the outputs.

Launch locally:

```bash
python app.py
```

Deploy on Hugging Face Spaces by pushing `app.py` and `bpe_tokenizer_minbpe.json`; the Space automatically serves the Blocks UI.

## Sample Interface

![Tokenizer Demo](SamplePage.png)

