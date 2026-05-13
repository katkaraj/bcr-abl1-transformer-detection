import concurrent.futures
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FOLDER = Path("data/input_fasta")
OUTPUT_FOLDER = Path("outputs/ntv2_embeddings")

MODEL_NAME = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"

BATCH_SIZE = 4
MAX_LEN = 1671
LAYER = 20
MAX_WORKERS = 16

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# LOAD FASTA FILE
# ============================================================

def load_sequences(file_path):
    data = []

    with open(file_path, "r") as f:
        header = None
        seq_lines = []

        for line in f:
            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):
                if header and seq_lines:
                    data.append({
                        "header": header,
                        "sequence": "".join(seq_lines)
                    })

                header = line[1:]
                seq_lines = []

            else:
                seq_lines.append(line)

        if header and seq_lines:
            data.append({
                "header": header,
                "sequence": "".join(seq_lines)
            })

    return data


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize_parallel(sequences, tokenizer, max_workers=16):

    print(f"Tokenizing {len(sequences)} sequences...")

    def tokenize(seq):

        output = tokenizer(
            seq,
            return_tensors=None,
            truncation=False,
            padding=False,
            add_special_tokens=False
        )

        return output["input_ids"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        tokens = list(executor.map(tokenize, sequences))

    return tokens


# ============================================================
# PADDING
# ============================================================

def pad_tokens(token_list, max_len, pad_value):

    padded = np.full(
        (len(token_list), max_len),
        pad_value,
        dtype=np.int32
    )

    for i, tokens in enumerate(token_list):

        length = min(len(tokens), max_len)
        padded[i, :length] = tokens[:length]

    return padded


# ============================================================
# EMBEDDING EXTRACTION
# ============================================================

def embed_nt(
    tokens,
    batch_size,
    emb_positions,
    model,
    tokenizer,
    layer_idx,
    device
):

    print(f"Extracting embeddings from layer {layer_idx}...")

    pad_id = tokenizer.pad_token_id

    num_samples = tokens.shape[0]
    num_batches = (num_samples + batch_size - 1) // batch_size

    embeddings = []

    for batch_idx in range(num_batches):

        batch_tokens = tokens[
            batch_idx * batch_size:(batch_idx + 1) * batch_size
        ]

        if len(batch_tokens) == 0:
            continue

        batch_tokens = torch.tensor(
            batch_tokens,
            dtype=torch.long,
            device=device
        )

        attention_mask = (batch_tokens != pad_id).long()

        with torch.no_grad():

            outputs = model(
                batch_tokens,
                attention_mask=attention_mask,
                encoder_attention_mask=attention_mask,
                output_hidden_states=True
            )

            layer_embeddings = outputs.hidden_states[layer_idx]

        batch_positions = emb_positions[
            batch_idx * batch_size:(batch_idx + 1) * batch_size
        ]

        for i, pos in enumerate(batch_positions):

            true_length = attention_mask[i].sum().item()
            safe_pos = min(pos, true_length - 1)

            embedding = layer_embeddings[i, safe_pos, :].cpu().numpy()

            embeddings.append(embedding)

        print(f"Batch {batch_idx + 1}/{num_batches} processed")

    return np.vstack(embeddings)


# ============================================================
# MAIN
# ============================================================

def main():

    print(f"Using device: {DEVICE}")

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    fasta_files = list(INPUT_FOLDER.glob("*.fasta"))

    if not fasta_files:
        print("No FASTA files found.")
        return

    start_total = time.time()

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print(f"Loading model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    model = AutoModelForMaskedLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    ).to(DEVICE)

    model.eval()

    pad_id = tokenizer.pad_token_id

    all_metrics = []

    # --------------------------------------------------------
    # Process FASTA files
    # --------------------------------------------------------

    for fasta_path in fasta_files:

        print(f"\n=== Processing {fasta_path.name} ===")

        start_file = time.time()

        sequences = load_sequences(fasta_path)

        seq_texts = [s["sequence"] for s in sequences]

        token_lists = tokenize_parallel(
            seq_texts,
            tokenizer,
            max_workers=MAX_WORKERS
        )

        tokens = pad_tokens(
            token_lists,
            MAX_LEN,
            pad_id
        )

        emb_positions = [
            min(len(seq), MAX_LEN) // 2
            for seq in seq_texts
        ]

        embeddings = embed_nt(
            tokens=tokens,
            batch_size=BATCH_SIZE,
            emb_positions=emb_positions,
            model=model,
            tokenizer=tokenizer,
            layer_idx=LAYER,
            device=DEVICE
        )

        # ----------------------------------------------------
        # Save embeddings
        # ----------------------------------------------------

        output_name = fasta_path.stem
        output_path = OUTPUT_FOLDER / f"{output_name}.csv"

        pd.DataFrame(embeddings).to_csv(
            output_path,
            index=False,
            header=False
        )

        print(f"Saved: {output_path}")

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        total_time = time.time() - start_file

        metrics = {
            "file": fasta_path.name,
            "num_sequences": len(seq_texts),
            "embedding_dim": embeddings.shape[1],
            "total_time_s": total_time,
            "time_per_sequence_s": total_time / len(seq_texts)
        }

        all_metrics.append(metrics)

    # --------------------------------------------------------
    # Save global metrics
    # --------------------------------------------------------

    pd.DataFrame(all_metrics).to_csv(
        OUTPUT_FOLDER / "all_metrics.csv",
        index=False
    )

    print(f"\nTOTAL TIME: {time.time() - start_total:.2f} s")
    print("All files processed.")


if __name__ == "__main__":
    main()