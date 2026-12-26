import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import sentence_transformers
import torch

from fintrust_ai.retrieval.embeddings import (
    EmbeddingModel,
    MODEL_NAME,
    QUERY_PREFIX,
)
from fintrust_ai.retrieval.index import EvidenceIndex
from fintrust_ai.retrieval.table_representation import (
    extract_record_evidence_v2,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["train", "dev", "test"],
        default="dev",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--device",
        choices=["mps", "cpu"],
        default=None,
    )

    args = parser.parse_args()

    data_path = Path(
        f"data/raw/finqa/{args.split}.json"
    )

    output_dir = Path(
        f"data/processed/embeddings/"
        f"{args.split}_v2_bge_small"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    start = perf_counter()

    dataset_bytes = data_path.read_bytes()

    records = json.loads(dataset_bytes)

    index = EvidenceIndex()

    candidate_sets = defaultdict(set)

    print("=" * 70)
    print("FINTRUST AI - EVIDENCE EMBEDDING GENERATION")
    print("=" * 70)

    print("\nDataset:", data_path)
    print("Questions:", len(records))

    for record in records:

        evidence = extract_record_evidence_v2(
            record
        )

        index.add_many(evidence)

        candidate_sets[record["filename"]].add(
            frozenset(
                item.evidence_id
                for item in evidence
            )
        )

    differing_documents = sum(
        len(sets) > 1
        for sets in candidate_sets.values()
    )

    evidence_items = sorted(
        index.all_evidence(),
        key=lambda item: item.evidence_id,
    )

    evidence_ids = [
        item.evidence_id
        for item in evidence_items
    ]

    texts = [
        item.content
        for item in evidence_items
    ]

    content_bytes = json.dumps(
        list(zip(evidence_ids, texts)),
        ensure_ascii=False,
    ).encode("utf-8")

    print("Documents:", index.document_count)
    print("Unique evidence:", len(evidence_items))

    print(
        "Documents with differing candidate sets:",
        differing_documents,
    )

    print("\nLoading embedding model...")

    model = EmbeddingModel(
        batch_size=args.batch_size,
        device=args.device,
    )

    print("Model:", model.model_name)
    print("Device:", model.device)
    print("Batch size:", model.batch_size)
    print("Dimensions:", model.dimension)

    print("\nGenerating evidence embeddings...")

    encode_start = perf_counter()

    embeddings = model.encode_documents(
        texts,
        show_progress=True,
    )

    encoding_time = (
        perf_counter() - encode_start
    )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    assert embeddings.shape == (
        len(evidence_items),
        model.dimension,
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-5,
    )

    embedding_path = (
        output_dir / "embeddings.npy"
    )

    metadata_path = (
        output_dir / "metadata.json"
    )

    np.save(
        embedding_path,
        embeddings,
        allow_pickle=False,
    )

    metadata = {
        "split": args.split,
        "representation": "v2",
        "model_name": MODEL_NAME,
        "query_prefix": QUERY_PREFIX,
        "device": model.device,
        "batch_size": model.batch_size,
        "dimension": model.dimension,
        "max_sequence_length": model.model.max_seq_length,
        "normalized": True,
        "dtype": str(embeddings.dtype),
        "dataset_sha256": hashlib.sha256(
            dataset_bytes
        ).hexdigest(),
        "evidence_sha256": hashlib.sha256(
            content_bytes
        ).hexdigest(),
        "sentence_transformers_version": (
            sentence_transformers.__version__
        ),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "evidence_count": len(evidence_items),
        "document_count": index.document_count,
        "differing_candidate_sets": (
            differing_documents
        ),
        "evidence_ids": evidence_ids,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nEMBEDDING VALIDATION")
    print("-" * 70)

    print("Shape:", embeddings.shape)
    print("Data type:", embeddings.dtype)

    print(
        "Minimum vector norm:",
        f"{norms.min():.6f}",
    )

    print(
        "Maximum vector norm:",
        f"{norms.max():.6f}",
    )

    print(
        "Normalization validation: PASSED"
    )

    print("\nPERFORMANCE")
    print("-" * 70)

    print(
        f"Encoding time: "
        f"{encoding_time:.4f} seconds"
    )

    print(
        f"Evidence per second: "
        f"{len(texts) / encoding_time:.2f}"
    )

    print(
        f"Matrix size: "
        f"{embeddings.nbytes / 1024**2:.2f} MiB"
    )

    print(
        f"Total time: "
        f"{perf_counter() - start:.4f} seconds"
    )

    print("\nSAVED FILES")
    print("-" * 70)

    print(embedding_path)
    print(metadata_path)

    print(
        "\nEmbedding generation completed successfully."
    )


if __name__ == "__main__":
    main()
