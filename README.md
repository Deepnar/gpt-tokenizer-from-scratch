# GPT Tokenizer From Scratch

A byte-level Byte Pair Encoding (BPE) tokenizer implemented from first principles in Python.

The repository follows Andrej Karpathy's **Let's build the GPT Tokenizer** walkthrough as a technical reference. It covers the progression from UTF-8 byte representation and pair-frequency counting to BPE training, vocabulary construction, encoding, and decoding. The trained tokenizer can also be used independently through a small Python script and an interactive terminal interface.

## What is implemented

- UTF-8 byte-level representation using the 256 possible byte values.
- BPE training by repeatedly merging the most frequent adjacent pair.
- A 1,024-token vocabulary consisting of 256 base byte tokens and 768 learned merges.
- Encoding text by applying the learned merge priorities.
- Decoding token IDs back into UTF-8 text.
- Saving the trained merge rules as a reusable tokenizer artifact.
- An interactive terminal interface for encoding text, decoding token IDs, checking round-trip reconstruction, and viewing vocabulary information.
- Notebook experiments with regex pre-tokenization and the `tiktoken` library for comparison.

## Repository contents

| File | Description |
| --- | --- |
| `tokenization.ipynb` | BPE training, vocabulary construction, encoding/decoding, and tokenizer experiments. |
| `bpe_tokenizer.py` | Loads the trained tokenizer, exposes `encode()` and `decode()`, and provides the interactive terminal interface. |
| `bpe_tokenizer.pkl` | Trained tokenizer data containing the base vocabulary size and learned merge rules. |
| `pyproject.toml` / `uv.lock` | Python project metadata and locked dependencies. |

## Using the tokenizer

The script and `bpe_tokenizer.pkl` must be in the same directory.

Run the interactive terminal interface:

```bash
python bpe_tokenizer.py
```

The menu supports:

1. Encoding text into token IDs.
2. Decoding token IDs back into text.
3. Encoding and decoding text to check round-trip reconstruction.
4. Viewing the vocabulary size and number of learned merges.

The tokenizer functions can also be imported into another Python script:

```python
from bpe_tokenizer import encode, decode, vocab_size

text = "Hello world!"

token_ids = encode(text)
print(token_ids)

decoded_text = decode(token_ids)
print(decoded_text)

print("Vocabulary size:", vocab_size)
```

The standalone tokenizer uses Python's standard library and the committed tokenizer artifact. It does not require the training corpus or another training run.

**Pickle note:** The tokenizer artifact is loaded using Python's `pickle` module. Only load the artifact distributed with this trusted repository; loading an untrusted pickle can execute arbitrary code.

## Training and notebook

The project uses [uv](https://docs.astral.sh/uv/) for its Python environment. Install the notebook dependencies with:

```bash
uv sync
```

Open the notebook with:

```bash
uv run jupyter lab tokenization.ipynb
```

The training cells expect a local `text.txt` file in the repository root. The raw corpus and training checkpoint are not included. The committed `bpe_tokenizer.pkl` can be used directly without the corpus or rerunning training.

## Training snapshot

The recorded training run produced the following results:

| Measurement | Result |
| --- | ---: |
| Vocabulary size | 1,024 |
| Learned merges | 768 |
| Training input | 5,261,816 UTF-8 bytes |
| Encoded training sequence | 2,253,395 token IDs |
| Average input bytes per token | 2.335 |

The final value is the ratio of input UTF-8 bytes to resulting token IDs for this training corpus. It measures sequence reduction, not compressed file size or expected performance on other datasets.

## Scope

This implementation focuses on the core byte-level BPE algorithm. The final tokenizer applies learned byte-pair merges directly; it does not include regex pre-tokenization or special-token handling, and its token IDs are not compatible with GPT-2/GPT-4 pretrained vocabularies.

The notebook includes regex-splitting and `tiktoken` comparisons, but these are separate experiments rather than part of the standalone tokenizer's encoding pipeline. The implementation follows the algorithmic walkthrough and keeps the training and inference steps explicit rather than optimizing for throughput.

## Reference

- Andrej Karpathy — [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE)
- [Andrej Karpathy's minBPE repository](https://github.com/karpathy/minbpe)

The code in this repository is an independent implementation developed alongside the walkthrough; it is not the official `minbpe` or `tiktoken` implementation.

## License

The original code in this repository is released under the [MIT License](LICENSE). Dataset materials and other third-party content remain subject to their respective terms.
