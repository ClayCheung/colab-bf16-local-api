# @title 检查 L4 环境与依赖
import sys
import subprocess
from importlib.metadata import version

if "model" in globals():
    raise RuntimeError("A model is already loaded. Verify its revision, dtype and device before reusing it with serve_bf16.py.")
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers[serving]==5.22.1", "accelerate==1.15.0", "safetensors>=0.7"], check=True)
import torch
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
assert torch.cuda.get_device_properties(0).total_memory >= 21 * 2**30, "Use an L4-class GPU or larger for this BF16 checkpoint"
print(torch.cuda.get_device_name(), "·", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2), "GiB")
print({p: version(p) for p in ("torch", "transformers", "accelerate", "safetensors", "huggingface_hub")})

# @title 下载固定版本，逐分片读取 Safetensors 文件头
import json
from collections import Counter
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

# @title 将 BF16 权重加载到 GPU，检查参数类型与设备
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from transformers.utils import logging as hf_logging

hf_logging.disable_progress_bar()
tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
model, loading_info = Qwen3_5ForConditionalGeneration.from_pretrained(
    checkpoint, dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True,
    use_safetensors=True, output_loading_info=True,
)
model.eval()
for issue in ("missing_keys", "mismatched_keys", "error_msgs"):
    assert not loading_info.get(issue), (issue, loading_info[issue])
print("Extra checkpoint keys:", len(loading_info.get("unexpected_keys", [])))
parameter_types = Counter()
for parameter in model.parameters():
    assert parameter.device.type == "cuda"
    parameter_types[str(parameter.dtype)] += parameter.numel()
assert parameter_types == {"torch.bfloat16": 9_409_813_744}, parameter_types
print("GPU parameter counts by dtype:", dict(parameter_types))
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
