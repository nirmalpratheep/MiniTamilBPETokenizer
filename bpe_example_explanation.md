# BPE Merges Explained with Examples

## What are "Merges Learned"?

In Byte Pair Encoding (BPE), **merges** are the rules that combine two adjacent tokens into a single new token. The tokenizer learns these merges during training by repeatedly finding the most frequent pairs and merging them.

## How BPE Works (Step by Step)

### Step 1: Start with Characters
Initially, words are split into individual characters:

**Example word:** "தமிழ்" (Tamil)

**Initial representation:**
```
த + ம் + இ + ழ் + </w>
```

Where `</w>` is a special end-of-word marker.

### Step 2: Find Most Frequent Pair
The algorithm counts all adjacent pairs and finds the most frequent one.

**Example corpus:**
- "தமிழ்" appears 100 times
- "மொழி" appears 80 times
- "நாடு" appears 60 times

**Adjacent pairs:**
- (த, ம்) appears 100 times
- (ம், இ) appears 100 times
- (இ, ழ்) appears 100 times
- (ழ், </w>) appears 100 times
- (ம, ொ) appears 80 times
- etc.

If (த, ம்) is the most frequent, it gets merged first.

### Step 3: Merge the Pair
The most frequent pair is merged into a single token:

**Before merge:**
```
த + ம் + இ + ழ் + </w>
```

**After merging (த, ம்):**
```
தம் + இ + ழ் + </w>
```

Now "தம்" is a single token instead of two separate characters.

### Step 4: Repeat
The process repeats, finding the next most frequent pair and merging it.

**After more merges:**
```
தமிழ் + </w>
```

Eventually, the entire word "தமிழ்" becomes a single token!

## Real Example with English

Let's trace through a simple English example:

### Initial State
**Word:** "hello"

**Characters:** `h + e + l + l + o + </w>`

**Vocabulary:** {h, e, l, o, </w} (5 tokens)

### Merge 1: Most frequent pair
If "ll" appears frequently in the corpus:
- **Merge:** (l, l) → "ll"
- **Result:** `h + e + ll + o + </w>`
- **Vocabulary:** {h, e, l, o, ll, </w} (6 tokens)

### Merge 2: Next most frequent pair
If "he" appears frequently:
- **Merge:** (h, e) → "he"
- **Result:** `he + ll + o + </w>`
- **Vocabulary:** {h, e, l, o, ll, he, </w} (7 tokens)

### Merge 3: Continue merging
If "ell" appears frequently:
- **Merge:** (e, ll) → "ell"
- **Result:** `h + ell + o + </w>`
- **Vocabulary:** {h, e, l, o, ll, he, ell, </w} (8 tokens)

### After Many Merges
Eventually, common words become single tokens:
- "hello" → single token
- "the" → single token
- "ing" → single token (common suffix)

## What Gets Saved as "Merges"

Each merge is recorded as a pair:

```python
merges = [
    (l, l),      # Merge 1: l + l → ll
    (h, e),      # Merge 2: h + e → he
    (e, ll),     # Merge 3: e + ll → ell
    (த, ம்),    # Merge 4: த + ம் → தம்
    ...
]
```

## Why This Matters

1. **Efficiency**: Common words/subwords become single tokens (fewer tokens needed)
2. **Vocabulary Size**: You control the vocabulary size (e.g., 5000 tokens)
3. **Handles Unknown Words**: Can break down unknown words into learned subwords
4. **Compression**: More frequent patterns = better compression

## Example: Tamil Word Processing

**Input:** "தமிழ் மொழி"

**Step 1 (characters):**
```
த + ம் + இ + ழ் + </w> + ம + ொ + ழி + </w>
```

**After learning merges:**
```
தமிழ் + </w> + மொழி + </w>
```

**Or even better (if learned):**
```
தமிழ் + </w> + மொழி + </w>
```

The tokenizer learns that "தமிழ்" and "மொழி" are common words and makes them single tokens!

## In Your Tokenizer

When you see:
```
Total merges learned: 4500
```

This means:
- Started with ~500 base characters/symbols
- Learned 4500 merge rules
- Total vocabulary = 500 + 4500 = 5000 tokens

Each merge rule tells the tokenizer: "When you see these two tokens together, combine them into one."

