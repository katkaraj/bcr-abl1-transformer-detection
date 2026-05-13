import random
from pathlib import Path

from Bio import SeqIO
from Bio.Seq import Seq

# ---------------------------------------------------------
# Nastavení
# ---------------------------------------------------------

INPUT_FASTA = "data/fusion_sequences_5kb.fasta"

OUTPUT_FASTA = "outputs/fusion_sequences_5kb_mutated.fasta"

MUTATION_RATE = 0.1

RANDOM_SEED = 42


# ---------------------------------------------------------
# Inicializace
# ---------------------------------------------------------

random.seed(RANDOM_SEED)


# ---------------------------------------------------------
# Funkce pro zavedení náhodných mutací
# ---------------------------------------------------------

def mutate_sequence(sequence, mutation_rate):

    sequence = list(sequence)

    sequence_length = len(sequence)

    n_mutations = int(sequence_length * mutation_rate)

    mutation_positions = random.sample(
        range(sequence_length),
        n_mutations
    )

    bases = ["A", "C", "G", "T"]

    for position in mutation_positions:

        original_base = sequence[position]

        new_base = random.choice(
            [b for b in bases if b != original_base]
        )

        sequence[position] = new_base

    return "".join(sequence)


# ---------------------------------------------------------
# Zpracování FASTA souboru
# ---------------------------------------------------------

mutated_records = []

for record in SeqIO.parse(INPUT_FASTA, "fasta"):

    original_sequence = str(record.seq).upper()

    mutated_sequence = mutate_sequence(
        original_sequence,
        MUTATION_RATE
    )

    record.seq = Seq(mutated_sequence)

    mutated_records.append(record)


# ---------------------------------------------------------
# Uložení výsledků
# ---------------------------------------------------------

Path("outputs").mkdir(exist_ok=True)

SeqIO.write(
    mutated_records,
    OUTPUT_FASTA,
    "fasta"
)


print("Hotovo")
print(f"Mutační frekvence: {MUTATION_RATE}")
print(f"Výstupní FASTA: {OUTPUT_FASTA}")