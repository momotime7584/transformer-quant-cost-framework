import argparse
import os
from pathlib import Path

import torch
from transformers import AutoModel


def save_baseline_fp16(model_name: str, out_path: str):
    Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)
    model.eval()
    torch.save(model, out_path)
    print(f"Saved baseline FP16 to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--out", default="models/fp16/distilbert_fp16.pt")
    args = parser.parse_args()
    save_baseline_fp16(args.model, args.out)


if __name__ == "__main__":
    main()
