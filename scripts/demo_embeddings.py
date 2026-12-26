from time import perf_counter

import torch
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-small-en-v1.5"

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("=" * 70)
print("FINTRUST AI - EMBEDDING MODEL DEMO")
print("=" * 70)

print("\nModel:", MODEL_NAME)
print("Device:", device)

start = perf_counter()

model = SentenceTransformer(
    MODEL_NAME,
    device=device,
)

print(
    f"Model loading time: "
    f"{perf_counter() - start:.4f} seconds"
)

sentences = [
    "Revenue increased in 2024.",
    "Sales grew during 2024.",
    "Operating expenses declined.",
    "The company issued new shares.",
    "Brazil is located in South America.",
    "Japan is located in Asia.",
]

start = perf_counter()

embeddings = model.encode(
    sentences,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=False,
)

elapsed = perf_counter() - start

print("\nEMBEDDING INFORMATION")
print("-" * 70)

print("Input sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)
print("Embedding dimensions:", embeddings.shape[1])
print("Data type:", embeddings.dtype)
print("Maximum sequence length:", model.max_seq_length)
print(f"Encoding time: {elapsed:.4f} seconds")

print("\nFIRST EMBEDDING")
print("-" * 70)

print("Sentence:", sentences[0])
print("First 10 dimensions:", embeddings[0][:10])

print("\nSEMANTIC SIMILARITY")
print("-" * 70)

similarities = embeddings @ embeddings.T

for index in range(1, len(sentences)):

    print(
        f"{sentences[0]}\n"
        f"{sentences[index]}\n"
        f"Similarity: "
        f"{similarities[0, index]:.4f}\n"
    )

assert embeddings.shape == (6, 384)

print("Embedding shape validation: PASSED")
print("\nDemo completed successfully.")
