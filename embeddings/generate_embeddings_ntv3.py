import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FOLDER = Path("data/input_fasta")
OUTPUT_FOLDER = Path("outputs/ntv3_embeddings")

MODEL_NAME = "InstaDeepAI/NTv3_650M_post"

BATCH_SIZE = 2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# LOAD FASTA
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
# NTv3 EMBEDDING EXTRACTION
# ============================================================

def embed_ntv3(
    sequences,
    model,
    tokenizer,
    batch_size,
    device
):

    embeddings_all = []

    species = ["human"] * len(sequences)

    for i in range(0, len(sequences), batch_size):

        batch_sequences = sequences[i:i + batch_size]
        batch_species = species[i:i + batch_size]

        batch = tokenizer(
            batch_sequences,
            add_special_tokens=False,
            padding=True,
            pad_to_multiple_of=128,
            return_tensors="pt"
        )

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        species_ids = model.encode_species(batch_species).to(device)

        with torch.no_grad():

            outputs = model(
                input_ids=input_ids,
                species_ids=species_ids
            )

        batch_embeddings = outputs.embedding.cpu().numpy()

        for j, embedding in enumerate(batch_embeddings):

            true_length = attention_mask[j].sum().item()

            middle_position = true_length // 2

            embeddings_all.append(
                embedding[middle_position]
            )

    return np.vstack(embeddings_all)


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

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    ).to(DEVICE)

    model.eval()

    all_metrics = []

    # --------------------------------------------------------
    # Process FASTA files
    # --------------------------------------------------------

    for fasta_path in fasta_files:

        print(f"\n=== Processing {fasta_path.name} ===")

        start_file = time.time()

        sequences_data = load_sequences(fasta_path)

        seq_texts = [
            s["sequence"]
            for s in sequences_data
        ]

        embeddings = embed_ntv3(
            sequences=seq_texts,
            model=model,
            tokenizer=tokenizer,
            batch_size=BATCH_SIZE,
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

        if torch.cuda.is_available():

            metrics["max_gpu_memory_gb"] = (
                torch.cuda.max_memory_allocated() / 1e9
            )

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