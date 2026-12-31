# GPT Tokenizer From Scratch

A hands-on implementation of a basic byte-level Byte Pair Encoding (BPE) tokenizer in Python, developed while following Andrej Karpathy's **Let's build the GPT Tokenizer** walkthrough.

The notebook works through the BPE algorithm from UTF-8 bytes and pair-frequency counting to merge training, vocabulary construction, encoding, and decoding. The trained merge rules are also saved as a reusable tokenizer artifact and exposed through a small Python script with an interactive terminal interface.

## What is implemented

- UTF-8 byte-level representation, starting with the 256 possible byte values.
- BPE training by repeatedly merging the most frequent adjacent pair.
- A 1,024-entry vocabulary: 256 base byte tokens and 768 learned merges.
- Encoding new text by applying the learned merge priorities.
- Decoding token IDs back into UTF-8 text.
- Saving the learned merges in `bpe_tokenizer.pkl`, separate from the larger training checkpoint.
- An interactive terminal interface for encoding text, decoding token IDs, running round-trip checks, and viewing vocabulary information.
- Exploratory notebook comparisons of regex pre-tokenization and the `tiktoken` library.

## Repository contents

| File | Purpose |
| --- | --- |
| `tokenization.ipynb` | Walkthrough of byte-level BPE training, vocabulary construction, encoding/decoding, and tokenizer experiments. |
| `bpe_tokenizer.py` | Loads the trained tokenizer, exposes `encode()` and `decode()`, and provides an interactive terminal menu. |
| `bpe_tokenizer.pkl` | Trained tokenizer artifact containing the base vocabulary size and learned merge rules. |
| `pyproject.toml` / `uv.lock` | Python project metadata and locked dependencies. |

## Using the trained tokenizer

The tokenizer script and `bpe_tokenizer.pkl` must be in the same directory.

Run the interactive terminal interface:

```bash
python bpe_tokenizer.py
```

The menu supports:

1. Encode text into token IDs.
2. Decode a list of token IDs into text.
3. Encode and decode text to check that the original input is recovered.
4. Display vocabulary and merge information.

The same functions can also be imported into another Python script:

```python
from bpe_tokenizer import encode, decode, vocab_size

text = "Hello world!"

token_ids = encode(text)
print(token_ids)

decoded_text = decode(token_ids)
print(decoded_text)

print("Vocabulary size:", vocab_size)
```

The standalone tokenizer uses Python's standard library. It does not need the notebook's training corpus or a new training run; the saved artifact supplies the learned merges.

**Pickle note:** `bpe_tokenizer.pkl` is loaded with Python's `pickle` module. Only load this artifact from the trusted repository; loading an untrusted pickle can execute arbitrary code.

## Training and notebook

The project uses [uv](https://docs.astral.sh/uv/) for its Python environment. To install the declared notebook dependencies:

```bash
uv sync
```

Open the notebook:

```bash
uv run jupyter lab tokenization.ipynb
```

The training cells expect a local `text.txt` file in the repository root. The raw corpus is not included in the repository. The committed `bpe_tokenizer.pkl` can be used directly without the corpus or rerunning training.

## Training snapshot

In the recorded training run:

| Measurement | Result |
| --- | ---: |
| Vocabulary size | 1,024 |
| Learned merges | 768 |
| Training input | 5,261,816 UTF-8 bytes |
| Encoded training sequence | 2,253,395 token IDs |
| Average input bytes per token | 2.335 |

The final value is the ratio of input UTF-8 bytes to resulting token IDs for this training corpus. It is a basic measure of sequence reduction, not a claim about compressed file size or performance on other datasets.

## Scope

This is an educational, from-scratch implementation of **basic byte-level BPE**. The final tokenizer applies learned byte-pair merges directly; it does not implement regex pre-tokenization or special-token handling, and it is not compatible with GPT-2/GPT-4 token IDs or their pretrained vocabularies.

The notebook includes small experiments with regex splitting and `tiktoken` for comparison, but those experiments are not part of the standalone tokenizer's encoding pipeline. The implementation prioritizes making the training and inference steps visible over optimized throughput.

## Reference

- Andrej Karpathy — [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE)
- [Andrej Karpathy's minBPE repository](https://github.com/karpathy/minbpe)

This is an independent learning implementation developed while following the walkthrough. It is not the official `minbpe` or `tiktoken` implementation.
