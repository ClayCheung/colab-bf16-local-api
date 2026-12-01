"""Load the pinned Heretic checkpoint and check its storage and runtime precision."""

from collections import Counter


def check_gpu(precision, native_bf16, capability, free_gib):
    # Includes space for temporary tensors and short requests. Longer inputs need a separate test.
    minimum_gib = {"bf16": 20, "int8": 12, "int4": 8}
    if precision not in minimum_gib:
        raise ValueError("Set MODEL_PRECISION to bf16, int8 or int4.")
    if precision == "bf16" and not native_bf16:
        raise RuntimeError("Native BF16 is unavailable. Use ./remote.sh load with auto to select pre-quantized weights on T4.")
    if precision in ("int4", "int8") and capability == (7, 5):
        raise RuntimeError("Use ./remote.sh load to fetch pre-quantized GGUF on T4.")
    if precision != "bf16" and capability < (7, 5):
        raise RuntimeError("The quantized path requires a T4 or newer NVIDIA GPU.")
    if free_gib < minimum_gib[precision]:
        raise RuntimeError(
            f"{precision} needs at least {minimum_gib[precision]} GiB free for a short test; "
            f"found {free_gib:.2f} GiB. Check the active workload with the owner before changing precision."
        )


def check_loaded_precision(model, precision):
    import torch

    counts = Counter()
    for parameter in model.parameters():
        if parameter.device != torch.device("cuda:0"):
            raise RuntimeError(f"Expected every parameter on cuda:0, found {parameter.device}.")
        counts[parameter.dtype] += parameter.numel()
    if precision == "bf16":
        if counts != {torch.bfloat16: 9_409_813_744}:
            raise RuntimeError(f"Expected all parameters in the original BF16 precision, found {counts}.")
    elif precision in ("int4", "int8"):
        import bitsandbytes as bnb

        is_four_bit = precision == "int4"
        layer_type = bnb.nn.Linear4bit if is_four_bit else bnb.nn.Linear8bitLt
        storage = torch.uint8 if is_four_bit else torch.int8
        flag = "is_loaded_in_4bit" if is_four_bit else "is_loaded_in_8bit"
        layers = [layer for layer in model.modules() if isinstance(layer, layer_type)]
        if not getattr(model, flag, False) or not layers or any(layer.weight.dtype != storage for layer in layers):
            raise RuntimeError(f"The loaded model does not have the expected {precision} packed linear weights.")
    else:
        raise ValueError("Set MODEL_PRECISION to bf16, int8 or int4.")
    return {str(dtype): count for dtype, count in counts.items()}


if __name__ == "__main__":
    # @title 检查 GPU 和所选精度
    import os
    import sys
    import subprocess
    from importlib.metadata import version

    if "model" in globals():
        raise RuntimeError("A model is already loaded. Verify its revision, dtype and device before reusing it with serve_bf16.py.")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Connect an authorized CUDA GPU runtime first.")
    precision = os.environ.get("MODEL_PRECISION", "bf16")
    free_bytes, _ = torch.cuda.mem_get_info(0)
    check_gpu(precision, torch.cuda.is_bf16_supported(including_emulation=False),
              torch.cuda.get_device_capability(0), free_bytes / 2**30)
    print(torch.cuda.get_device_name(0), f"· {free_bytes / 2**30:.2f} GiB free · {precision}", flush=True)
    packages = ["transformers[serving]==5.22.1", "accelerate==1.15.0", "safetensors>=0.7"]
    if precision != "bf16":
        packages.append("bitsandbytes==0.50.2")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
    print({p: version(p) for p in ("torch", "transformers", "accelerate", "safetensors", "huggingface_hub")})
    if precision != "bf16":
        print("bitsandbytes", version("bitsandbytes"))

    # @title 下载固定版本，逐分片读取 Safetensors 文件头
    import json
    from pathlib import Path
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import disable_progress_bars
    from safetensors import safe_open

    disable_progress_bars()
    model_id = "xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic"
    revision = "fbccdc6adf70a1981e8f40e91a8370e428e4f998"
    checkpoint = Path(snapshot_download(model_id, revision=revision,
                                        allow_patterns=["*.json", "*.jinja", "*.safetensors"], max_workers=4))
    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    stored_types = Counter()
    for shard in sorted(set(weight_map.values())):
        with safe_open(checkpoint / shard, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                if weight_map.get(name) == shard:
                    stored_types[tensors.get_slice(name).get_dtype()] += 1
    assert stored_types == {"BF16": len(weight_map)}, stored_types
    print("Revision:", checkpoint.name)
    print("Checkpoint:", len(set(weight_map.values())), "shards,", dict(stored_types), "tensors")

    # @title 将固定 BF16 权重按所选精度加载到 GPU
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    load_options = {"dtype": torch.bfloat16}
    if precision != "bf16":
        from transformers import BitsAndBytesConfig

        # Turing (T4) supports FP16 computation and 4/8-bit storage, without native BF16.
        load_options = {
            "dtype": torch.float16,
            "quantization_config": BitsAndBytesConfig(
                load_in_8bit=(precision == "int8"),
                load_in_4bit=(precision == "int4"),
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            ),
        }

    colab_smoke_model_id = None
    model, loading_info = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, device_map={"": "cuda:0"}, local_files_only=True, **load_options,
        use_safetensors=True, output_loading_info=True,
    )
    model.eval()
    for issue in ("missing_keys", "mismatched_keys", "error_msgs"):
        assert not loading_info.get(issue), (issue, loading_info[issue])
    print("Extra checkpoint keys:", len(loading_info.get("unexpected_keys", [])))
    print("Loaded precision:", precision, "· CUDA storage elements by dtype:", check_loaded_precision(model, precision))
    print("Allocated after load (GiB):", round(torch.cuda.memory_allocated() / 2**30, 2))

    # @title 先试生成一个 token，再验证中文短问答
    import time

    @torch.inference_mode()
    def ask(prompt, max_new_tokens=32):
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True,
            enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt",
        ).to(model.device)
        result = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        new_tokens = result[0, inputs["input_ids"].shape[1]:]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    smoke = ask("2 + 3 = ? Reply with the digit only.", max_new_tokens=1)
    print("Single-token smoke test:", repr(smoke))
    assert smoke, "No visible text from the one-token test"
    question = "中国的首都是哪座城市？只回答城市名。"
    torch.cuda.synchronize()
    started = time.perf_counter()
    answer = ask(question)
    torch.cuda.synchronize()
    print("问题：", question)
    print("回答：", answer)
    print("生成耗时（秒）：", round(time.perf_counter() - started, 2))
    print("峰值已分配显存（GiB）：", round(torch.cuda.max_memory_allocated() / 2**30, 2))
    assert "北京" in answer, answer
    colab_smoke_model_id = id(model)
