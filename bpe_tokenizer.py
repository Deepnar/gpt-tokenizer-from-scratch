
import pickle
import ast
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("bpe_tokenizer.pkl")

with open(MODEL_PATH, "rb") as f:
    tokenizer_data = pickle.load(f)

merges = tokenizer_data["merges"]
base_vocab_size = tokenizer_data["base_vocab_size"]

vocab = {idx: bytes([idx]) for idx in range(base_vocab_size)}

for (p0, p1), idx in merges.items():
    vocab[idx] = vocab[p0] + vocab[p1]

vocab_size = len(vocab)


def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids, pair, idx):
    newids = []
    i = 0

    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1

    return newids


def encode(text):
    tokens = list(text.encode("utf-8"))

    while len(tokens) >= 2:
        stats = get_stats(tokens)
        pair = min(stats, key=lambda p: merges.get(p, float("inf")))

        if pair not in merges:
            break

        idx = merges[pair]
        tokens = merge(tokens, pair, idx)

    return tokens


def decode(ids):
    tokens = b"".join(vocab[idx] for idx in ids)
    text = tokens.decode("utf-8", errors="replace")
    return text




def parse_token_ids(user_input):
    try:
        ids = ast.literal_eval(user_input)

        if isinstance(ids, int) and not isinstance(ids, bool):
            ids = [ids]

        if not isinstance(ids, (list, tuple)):
            raise ValueError("Enter a list of token IDs.")

        if not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
            raise ValueError("Token IDs must be integers.")

        return list(ids)

    except (SyntaxError, ValueError):
        raise ValueError("Invalid input. Enter token IDs like [113, 119, 262].")


def show_menu():
    print("\n" + "=" * 45)
    print("       BYTE-LEVEL BPE TOKENIZER")
    print("=" * 45)
    print(f"Vocabulary size: {vocab_size}")
    print("\n1. Encode text")
    print("2. Decode token IDs")
    print("3. Encode and decode (round-trip test)")
    print("4. Vocabulary information")
    print("0. Exit")
    print("=" * 45)


def main():
    print("\nLoaded trained BPE tokenizer successfully.")

    while True:
        show_menu()
        choice = input("\nSelect an option: ").strip()

        try:
            if choice == "1":
                text = input("\nEnter text to tokenize: ")

                ids = encode(text)

                print("\nToken IDs:")
                print(ids)
                print(f"\nNumber of tokens: {len(ids)}")

            elif choice == "2":
                raw_ids = input(
                    "\nEnter token IDs (e.g. [113, 119, 262]): "
                )

                ids = parse_token_ids(raw_ids)
                text = decode(ids)

                print("\nDecoded text:")
                print(text)

            elif choice == "3":
                text = input("\nEnter text: ")

                ids = encode(text)
                decoded = decode(ids)

                print("\nOriginal text:")
                print(text)

                print("\nToken IDs:")
                print(ids)

                print("\nDecoded text:")
                print(decoded)

                print("\nRound-trip successful:", decoded == text)

            elif choice == "4":
                print("\nTokenizer information")
                print(f"Base vocabulary: {base_vocab_size}")
                print(f"Learned merges: {len(merges)}")
                print(f"Total vocabulary: {vocab_size}")

            elif choice == "0":
                print("\nExiting tokenizer.")
                break

            else:
                print("\nInvalid choice. Please select a valid option.")

        except (ValueError, KeyError, TypeError) as e:
            print(f"\nError: {e}")

        except EOFError:
            print("\nExiting tokenizer.")
            break


if __name__ == "__main__":
    main()
