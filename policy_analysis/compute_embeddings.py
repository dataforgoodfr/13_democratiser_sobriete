"""Embed a parquet text column with a SentenceTransformer, streaming output.

Jean Zay-ready: --model may be a plain HF id (resolved under
$DSDIR/HuggingFace_Models when set, so compute nodes stay offline) or a
filesystem path. Used for policy embeddings before clustering:

    python compute_embeddings.py \\
        --input policies.parquet --output policy_embeddings.parquet \\
        --text-column policy_text --model Qwen/Qwen3-Embedding-4B
"""
import argparse
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


def resolve_model(model: str) -> str:
    if os.path.isdir(model):
        return model
    dsdir = os.environ.get("DSDIR")
    if dsdir:  # Jean Zay pre-staged model store
        return f"{dsdir}/HuggingFace_Models/{model}"
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B",
                    help="HF id (resolved under $DSDIR on Jean Zay) or local path")
    ap.add_argument("--text-column", default="text")
    ap.add_argument("--batch-size", type=int, default=16_384,
                    help="rows per parquet batch (larger = better length-bucketed encoding)")
    ap.add_argument("--encode-batch-size", type=int, default=512,
                    help="GPU batch size for SentenceTransformer.encode")
    ap.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    ap.add_argument("--shard", type=int, default=0, help="shard index in [0, --num-shards)")
    ap.add_argument("--num-shards", type=int, default=1, help="total shards for SLURM arrays")
    args = ap.parse_args()

    if not 0 <= args.shard < args.num_shards:
        ap.error("--shard must be in [0, --num-shards)")

    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    model = SentenceTransformer(
        resolve_model(args.model),
        model_kwargs={"torch_dtype": torch_dtype},
        device="cuda",
    )
    print(f"Model loaded ({args.dtype}, encode_batch_size={args.encode_batch_size}, "
          f"shard={args.shard}/{args.num_shards})")

    parquet_file = pq.ParquetFile(args.input)
    total_rows = parquet_file.metadata.num_rows
    n_batches = (total_rows + args.batch_size - 1) // args.batch_size
    print(f"Total rows: {total_rows:,}, Total batches: {n_batches:,}")

    writer = None

    try:
        for batch_idx, batch in enumerate(
            tqdm(
                parquet_file.iter_batches(batch_size=args.batch_size),
                total=n_batches,
                desc=f"Embedding shard {args.shard}/{args.num_shards}",
            )
        ):
            if batch_idx % args.num_shards != args.shard:
                continue

            texts = batch.column(args.text_column).to_pylist()
            embeddings = np.ascontiguousarray(
                model.encode(
                    texts,
                    batch_size=args.encode_batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                ),
                dtype=np.float32,
            )

            emb_arr = pa.FixedSizeListArray.from_arrays(
                pa.array(embeddings.reshape(-1), type=pa.float32()),
                embeddings.shape[1],
            )
            table = pa.Table.from_batches([batch]).append_column("embedding", emb_arr)
            if writer is None:
                writer = pq.ParquetWriter(args.output, table.schema)
            writer.write_table(table)

    finally:
        if writer:
            writer.close()

    print(f"Embeddings saved to {args.output}")


if __name__ == "__main__":
    main()
