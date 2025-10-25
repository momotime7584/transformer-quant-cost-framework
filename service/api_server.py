from fastapi import FastAPI, Query

from .engine_loader import load_engine, run_inference


app = FastAPI(title="Transformer Quant Cost Framework API")


def _engines():
    # Lazy load to avoid initializing TRT on import
    return {
        "fp16": load_engine("models/trt_engines/distilbert_fp16.plan"),
        "int8": load_engine("models/trt_engines/distilbert_int8.plan"),
        "sq": load_engine("models/trt_engines/distilbert_smoothquant_int8.plan"),
        "gptq": load_engine("models/trt_engines/distilbert_gptq_int8.plan"),
    }


@app.post("/infer")
def infer(text: str, engine: str = Query("fp16")):
    engines = _engines()
    if engine not in engines:
        return {"error": f"unknown engine '{engine}'"}
    runner = engines[engine]
    output = run_inference(runner, text)
    return {"engine": engine, "result": output}
