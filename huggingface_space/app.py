"""Tamil BPE Tokenizer Gradio App

This lightweight interface mimics the simplicity of tools such as
[tiktokenizer.f2api.com](https://tiktokenizer.f2api.com/) while serving the
custom Tamil BPE tokenizer trained in this project.

The Space exposes a single text box: enter any Tamil (or mixed) text and the
app returns the BPE tokens, token IDs, and basic compression statistics
(characters per token). The tokenizer is loaded from the JSON artifact produced
by the training notebook (`bpe_tokenizer_minbpe.json`).

Deployable as-is to Hugging Face Spaces (Gradio >= 4).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import gradio as gr


# ---------------------------------------------------------------------------
# Load tokenizer artefacts
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
POSSIBLE_TOKENIZER_DIRS = [ROOT_DIR / "tokenizer", ROOT_DIR.parent / "tokenizer"]
TOKENIZER_DIR = next((p for p in POSSIBLE_TOKENIZER_DIRS if p.exists()), None)
if TOKENIZER_DIR is None:
    raise FileNotFoundError(
        "Could not locate 'tokenizer/' directory next to app.py or one level up."
    )

TOKENIZER_PATH = TOKENIZER_DIR / "bpe_tokenizer_minbpe.json"
MAPPING_PATH = TOKENIZER_DIR / "bpe_tokenizer_minbpe_token_mapping.txt"
MAPPING_AVAILABLE = MAPPING_PATH.exists()

if not TOKENIZER_PATH.exists():
    raise FileNotFoundError(
        "Tokenizer file 'bpe_tokenizer_minbpe.json' not found in tokenizer directory. "
        "Ensure the tokenizer artifacts are available before launching the app."
    )

with TOKENIZER_PATH.open("r", encoding="utf-8") as f:
    tokenizer_data = json.load(f)

VOCAB: Dict[str, int] = {k: int(v) for k, v in tokenizer_data["vocab"].items()}
MERGES: List[Tuple[str, str]] = [tuple(pair) for pair in tokenizer_data["merges"]]
ID_TO_TOKEN: Dict[int, str] = {int(v): k for k, v in VOCAB.items()}

# Build a rank lookup for merge pairs (the lower the rank, the earlier the merge)
MERGE_RANK: Dict[Tuple[str, str], int] = {tuple(pair): i for i, pair in enumerate(MERGES)}

UNK_ID = VOCAB.get("<UNK>", 0)


# ---------------------------------------------------------------------------
# BPE encoding helpers (mirroring the minBPE implementation from the notebook)
# ---------------------------------------------------------------------------
def bpe_encode_word(word: str) -> List[str]:
    """Encode a single word into BPE tokens using the learned merges."""

    tokens = list(word) + ["</w>"]
    while True:
        if len(tokens) < 2:
            break

        pairs = list(zip(tokens, tokens[1:]))
        ranked_pairs = [
            (MERGE_RANK.get(pair, float("inf")), idx, pair)
            for idx, pair in enumerate(pairs)
        ]
        ranked_pairs.sort()

        best_rank, best_index, best_pair = ranked_pairs[0]
        if best_rank == float("inf"):
            break  # No more merges available

        tokens = (
            tokens[:best_index]
            + ["".join(best_pair)]
            + tokens[best_index + 2 :]
        )

    return tokens


def encode_text(text: str) -> Tuple[List[str], List[int]]:
    """Tokenize text into BPE tokens and their numeric IDs."""

    tokens: List[str] = []
    for word in text.split():
        tokens.extend(bpe_encode_word(word))

    ids = [VOCAB.get(token, UNK_ID) for token in tokens]
    return tokens, ids


def decode_ids(ids: List[int]) -> str:
    """Reconstruct text from token IDs (mainly for validation/debug)."""

    tokens = [ID_TO_TOKEN.get(i, "<UNK>") for i in ids]
    return "".join(tokens).replace("</w>", " ").strip()


# ---------------------------------------------------------------------------
# Gradio interface logic
# ---------------------------------------------------------------------------
def tokenize_interface(text: str) -> Tuple[str, str, str]:
    text = (text or "").strip()
    if not text:
        return "", "", "Enter some text to see tokens."

    tokens, token_ids = encode_text(text)
    decoded = decode_ids(token_ids)

    compression = (len(text) / len(token_ids)) if token_ids else 0.0

    tokens_display = " ".join(tokens)
    ids_display = " ".join(str(i) for i in token_ids)

    stats = [
        f"Characters: {len(text)}",
        f"Tokens: {len(token_ids)}",
        f"Compression (chars/tokens): {compression:.2f}" if token_ids else "Compression: n/a",
        f"Reconstructed: {decoded}",
    ]

    return tokens_display, ids_display, "\n".join(stats)


# ---------------------------------------------------------------------------
# Gradio Blocks layout (simple, Space-friendly)
# ---------------------------------------------------------------------------
EXAMPLE_TEXTS = [
    "தமிழ் ஒரு செழிப்பான மொழி",
    "திருக்குறள் உலகு புகழ் பெற்ற ஞான நூல்",
]


with gr.Blocks(title="Tamil BPE Tokenizer", theme=gr.themes.Soft(), css="""
.token-box {font-family: 'Fira Code', monospace; white-space: pre-wrap;}
.stats-box {background-color: #f6f8fa; padding: 0.75rem; border-radius: 0.5rem;}
""") as demo:
    gr.Markdown(
        """
        # 📝 Tamil BPE Tokenizer

        Enter Tamil text below to see how it is tokenized by the custom BPE model.
        Tokens and token IDs are shown in simple boxes, along with basic
        compression statistics (ratio of characters to tokens).
        """
    )

    with gr.Row():
        text_input = gr.Textbox(
            lines=6,
            label="Input Text",
            placeholder="இங்கே தமிழ் உரை எழுதவும்…",
        )

    with gr.Row():
        tokens_output = gr.Textbox(
            label="Tokens",
            elem_classes=["token-box"],
            lines=6,
            interactive=False,
            show_label=True,
        )
        ids_output = gr.Textbox(
            label="Token IDs",
            elem_classes=["token-box"],
            lines=6,
            interactive=False,
            show_label=True,
        )

    stats_output = gr.Markdown(elem_classes=["stats-box"])
    if MAPPING_AVAILABLE:
        with gr.Row():
            gr.File(
                value=str(MAPPING_PATH),
                label="Token Mapping (.txt)",
                interactive=False,
            )

    tokenize_btn = gr.Button("🔍 Tokenize", variant="primary")

    tokenize_btn.click(
        fn=tokenize_interface,
        inputs=text_input,
        outputs=[tokens_output, ids_output, stats_output],
    )
    text_input.submit(
        fn=tokenize_interface,
        inputs=text_input,
        outputs=[tokens_output, ids_output, stats_output],
    )

    with gr.Row():
        example_dropdown = gr.Dropdown(
            choices=EXAMPLE_TEXTS,
            label="Example Texts",
            value=None,
        )
        fill_btn = gr.Button("🔄 Load Example", size="sm")

    fill_btn.click(lambda txt: txt or "", inputs=example_dropdown, outputs=text_input)

# Footer
    gr.Markdown(
        """
        ---
        *Tokenizer trained with a minBPE-style algorithm on Project Madurai corpora.*
        """
    )


if __name__ == "__main__":
    demo.launch()
