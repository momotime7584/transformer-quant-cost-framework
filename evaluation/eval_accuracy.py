import argparse
import json
from typing import List, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def load_eval_dataset(path: str) -> List[Tuple[str, int]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            data.append((obj["text"], int(obj["label"])) )
    return data


def evaluate_accuracy(model_name_or_path: str, eval_path: str) -> float:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path, num_labels=2).to(device).eval()

    data = load_eval_dataset(eval_path)
    correct = 0
    with torch.no_grad():
        for text, label in data:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
            logits = model(**inputs).logits
            pred = int(torch.argmax(logits, dim=-1).item())
            correct += int(pred == label)
    return correct / max(1, len(data))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="HF model name or local checkpoint")
    parser.add_argument("--eval", required=True, help="Path to eval_dataset.jsonl")
    parser.add_argument("--out", default="accuracy_result.json")
    args = parser.parse_args()

    acc = evaluate_accuracy(args.model, args.eval)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "accuracy": acc}, f, indent=2)


if __name__ == "__main__":
    main()
