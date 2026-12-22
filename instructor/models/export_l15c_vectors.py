"""Instructor-only script: read the L15c shift log entries with a frozen pretrained language model.

Reads weeks/week-15/L15c/data/log-entries.csv, and writes pretrained.npy to the folder in the first
argument: one row per entry, the hidden vector of the last token at the last layer of
Qwen3-Embedding-0.6B (Apache 2.0 license), scaled to length one. The weights of the model never change.

Run from the repository root, with PyTorch and transformers installed:
    python instructor/models/export_l15c_vectors.py <folder>
"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "Qwen/Qwen3-Embedding-0.6B"
ENTRIES = Path(__file__).resolve().parents[2] / "weeks/week-15/L15c/data/log-entries.csv"


def main():
    with open(ENTRIES, encoding="utf-8") as file:
        entries = [row["entry"] for row in csv.DictReader(file)]
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.padding_side = "left"  # puts the last token of every entry in the last column
    model = AutoModel.from_pretrained(MODEL, dtype=torch.float32).eval()
    batch = tokenizer(entries, return_tensors="pt", padding=True)
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state[:, -1]
    vectors = torch.nn.functional.normalize(hidden, dim=1).numpy().astype(np.float32)
    np.save(Path(sys.argv[1]) / "pretrained.npy", vectors)
    print("wrote", vectors.shape)


if __name__ == "__main__":
    main()
