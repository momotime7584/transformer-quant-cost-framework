import argparse
import torch
from transformers import AutoModel, AutoTokenizer


def export_to_onnx(model_path_pt: str, onnx_out: str, seq_len: int = 128, batch_size: int = 1,
                   model_name: str = "distilbert-base-uncased") -> None:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Create dummy fixed-size inputs
    encoded = tokenizer("hello world", return_tensors="pt")
    input_ids = torch.randint(low=10, high=20000, size=(batch_size, seq_len), dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)

    # Load model (baseline saved torch or from HF directly)
    try:
        model = torch.load(model_path_pt, map_location="cpu")
    except Exception:
        model = AutoModel.from_pretrained(model_name)
    model.eval()

    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        onnx_out,
        input_names=["input_ids", "attention_mask"],
        output_names=["hidden_states"],
        opset_version=17,
        dynamic_axes=None,  # fixed shape for better TRT optimization profile
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt", dest="pt", required=True, help="Path to .pt weights (or will fallback to HF model)")
    parser.add_argument("--onnx", dest="onnx", required=True, help="Output ONNX path")
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    args = parser.parse_args()
    export_to_onnx(args.pt, args.onnx, args.seq_len, args.batch_size, args.model_name)
