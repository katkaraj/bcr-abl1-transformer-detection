from pathlib import Path

import pandas as pd
from pyfaidx import Fasta
from tqdm import tqdm

# ---------------------------------------------------------
# Nastavení
# ---------------------------------------------------------

METADATA_FILE = "data/fusion_metadata.xlsx"
REFERENCE_GENOME = "reference/hg19.fa"

WINDOW_SIZE = 1000

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / f"fusion_sequences_{WINDOW_SIZE//1000}kb.csv"
OUTPUT_FASTA = OUTPUT_DIR / f"fusion_sequences_{WINDOW_SIZE//1000}kb.fasta"


# ---------------------------------------------------------
# Načtení metadat
# ---------------------------------------------------------

df = pd.read_excel(METADATA_FILE)

# odstranění duplicitních vzorků
df = df.drop_duplicates(subset=["odber"])

# úprava názvů chromozomů
df["ch_bcr"] = (
    df["ch_bcr"]
    .astype(str)
    .str.replace(".0", "", regex=False)
)

df["ch_abl"] = (
    df["ch_abl"]
    .astype(str)
    .str.replace(".0", "", regex=False)
)

df["ch_bcr"] = df["ch_bcr"].apply(
    lambda x: x if x.startswith("chr") else f"chr{x}"
)

df["ch_abl"] = df["ch_abl"].apply(
    lambda x: x if x.startswith("chr") else f"chr{x}"
)

genome = Fasta(REFERENCE_GENOME)


# ---------------------------------------------------------
# Funkce pro extrakci sekvencí
# ---------------------------------------------------------

def get_bcr_context(chromosome, position, window):

    start = max(0, position - window)
    end = position

    return genome[chromosome][start:end].seq.upper()


def get_abl_context(chromosome, position, window):

    start = position
    end = position + window

    return genome[chromosome][start:end].seq.upper()


# ---------------------------------------------------------
# Generování fúzních sekvencí
# ---------------------------------------------------------

sequences = []
fasta_records = []

for _, row in tqdm(df.iterrows(), total=len(df)):

    sample_id = row["odber"]

    rearrangement = row.get("prestavba", "unknown")

    if pd.isna(rearrangement):
        rearrangement = "unknown"

    # breakpoint pozice
    bcr_chr = row["ch_bcr"]
    bcr_pos = int(float(row["pozice_bcr"]))

    abl_chr = row["ch_abl"]
    abl_pos = int(float(row["pozice_abl"]))

    # extrakce kontextu
    bcr_seq = get_bcr_context(
        bcr_chr,
        bcr_pos,
        WINDOW_SIZE
    )

    abl_seq = get_abl_context(
        abl_chr,
        abl_pos,
        WINDOW_SIZE
    )

    # spojení sekvencí
    fusion_sequence = bcr_seq + abl_seq

    breakpoint_position = len(bcr_seq)

    sequences.append({
        "sample": sample_id,
        "rearrangement": rearrangement,
        "sequence": fusion_sequence,
        "breakpoint": breakpoint_position,
        "length": len(fusion_sequence)
    })

    # FASTA záznam
    fasta_header = (
        f">{sample_id}"
        f"|rearrangement={rearrangement}"
        f"|breakpoint={breakpoint_position}"
        f"|length={len(fusion_sequence)}"
    )

    fasta_records.append(
        f"{fasta_header}\n{fusion_sequence}"
    )


# ---------------------------------------------------------
# Uložení CSV
# ---------------------------------------------------------

output_df = pd.DataFrame(sequences)

output_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ---------------------------------------------------------
# Uložení FASTA
# ---------------------------------------------------------

with open(OUTPUT_FASTA, "w") as fasta_file:

    fasta_file.write(
        "\n".join(fasta_records)
    )


print("Hotovo")
print(f"Počet sekvencí: {len(output_df)}")
print(f"CSV: {OUTPUT_CSV}")
print(f"FASTA: {OUTPUT_FASTA}")