"""
Gathers the txt files of a batch into raw_texts.parquet.

    python save_txt_as_parquet.py outputs/batch_8

Without argument, works in the current directory (expects ./txt), as before.
"""
import os
import sys

import pandas as pd
from tqdm import tqdm

folder = sys.argv[1] if len(sys.argv) > 1 else "."
txt_dir = os.path.join(folder, "txt")

d = {}
for filename in tqdm(os.listdir(txt_dir)):
    oaid = filename.split(".")[0]
    with open(os.path.join(txt_dir, filename), "r", encoding="utf-8") as f:
        text = f.read()
    d[oaid] = text

df = pd.DataFrame.from_dict(d, orient="index", columns=["text"])
df.index.name = "oa_id"
df["length"] = df["text"].str.len()
df.to_parquet(os.path.join(folder, "raw_texts.parquet"))
print(f"{len(df)} texts saved to {os.path.join(folder, 'raw_texts.parquet')}")
