import argparse
import os

try:
    import tensorrt as trt
except Exception:  # pragma: no cover
    trt = None

from quant_methods.trt_calibrator import BertCalibrator
from .trt_utils import get_logger


def build_engine(onnx_path: str, plan_path: str, int8: bool = False, calibrator=None,
                 max_batch_size: int = 1, seq_len: int = 128):
    if trt is None:
        raise RuntimeError("TensorRT is not available. Install TensorRT and retry.")
    logger = get_logger(__name__)
    logger.info("Building TensorRT engine from %s -> %s (int8=%s)", onnx_path, plan_path, int8)

    logger_trt = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger_trt)
    network_flags = (1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    network = builder.create_network(network_flags)

    parser = trt.OnnxParser(network, logger_trt)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                err = parser.get_error(i)
                logger.error("ONNX parse error: %s", err)
            raise RuntimeError("Failed to parse ONNX")

    config = builder.create_builder_config()
    config.max_workspace_size = 4 << 30  # 4GB

    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    if int8 and builder.platform_has_fast_int8:
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = calibrator
        try:
            config.set_quantization_flag(trt.QuantizationFlag.PER_CHANNEL_WEIGHTS)
        except Exception:
            pass

    # Optional: force precision for sensitive layers like softmax/layernorm
    # for i in range(network.num_layers):
    #     layer = network.get_layer(i)
    #     if 'softmax' in (layer.name or '').lower():
    #         layer.precision = trt.DataType.FLOAT
    #         layer.set_output_type(0, trt.DataType.FLOAT)

    profile = builder.create_optimization_profile()
    input0 = network.get_input(0).name  # input_ids
    input1 = network.get_input(1).name  # attention_mask
    profile.set_shape(input0, min=(1, seq_len), opt=(max_batch_size, seq_len), max=(max_batch_size, seq_len))
    profile.set_shape(input1, min=(1, seq_len), opt=(max_batch_size, seq_len), max=(max_batch_size, seq_len))
    config.add_optimization_profile(profile)

    engine = builder.build_engine(network, config)
    with open(plan_path, "wb") as f:
        f.write(engine.serialize())


def _cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--calib", help="Path to calibration jsonl file")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--calib_cache", type=str, default=None)
    args = parser.parse_args()

    calibrator = None
    if args.int8:
        if not args.calib:
            raise SystemExit("--int8 requires --calib calibration file")
        calibrator = BertCalibrator(args.calib, args.batch, args.seq_len, cache_path=args.calib_cache)

    os.makedirs(os.path.dirname(args.plan), exist_ok=True)
    build_engine(args.onnx, args.plan, int8=args.int8, calibrator=calibrator, max_batch_size=args.batch, seq_len=args.seq_len)


if __name__ == "__main__":
    _cli()
