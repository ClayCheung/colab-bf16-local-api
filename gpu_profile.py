"""Resolve the installed GPU before downloading a model."""

import os


GGUF_SIZES = {"Q4_K_M": 5_780_092_768, "Q5_K_M": 6_642_546_528, "Q6_K": 7_558_903_648, "Q8_0": 9_786_062_688}


def gguf_minimum_gib(profile):
    # Approximate headroom for temporary tensors, a short prefill and cache.
    return GGUF_SIZES[profile] / 2**30 + 3


def select_profile(requested, native_bf16, capability, free_gib):
    value = requested.strip().lower() or "auto"
    if capability == (7, 5) and value == "auto":  # T4 is the Turing GPU offered by Colab.
        available = [profile for profile in GGUF_SIZES if free_gib >= gguf_minimum_gib(profile)]
        if not available:
            raise RuntimeError(f"T4 has {free_gib:.2f} GiB free. No listed GGUF fits the estimated memory budget.")
        raise RuntimeError(f"T4 has {free_gib:.2f} GiB free. Ask the owner to choose a GGUF and set "
                           f"MODEL_PRECISION explicitly. Available: {', '.join(available)}.")
    if value == "auto":
        value = "bf16" if native_bf16 and free_gib >= 20 else "q4_k_m"
    if capability == (7, 5):
        # Older int4/int8 scripts on T4 must never fetch the original checkpoint.
        value = {"int4": "q4_k_m", "int8": "q8_0"}.get(value, value)
    if value == "bf16" and not native_bf16:
        raise RuntimeError("This GPU has no native BF16. Choose an available pre-quantized GGUF profile.")
    if value.upper() in GGUF_SIZES:
        profile = value.upper()
        minimum = gguf_minimum_gib(profile)
    elif value in ("bf16", "int4", "int8"):
        profile = value
        minimum = {"bf16": 20, "int4": 8, "int8": 12}[value]
    else:
        raise ValueError("Use auto, bf16, Q4_K_M, Q5_K_M, Q6_K or Q8_0.")
    if capability < (7, 5) or free_gib < minimum:
        raise RuntimeError(f"{profile} requires a T4 or newer card and about {minimum:.1f} GiB free. Found {free_gib:.2f} GiB.")
    return profile


if __name__ == "__main__":
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU found in the authorized session.")
    free, _ = torch.cuda.mem_get_info(0)
    result = select_profile(os.environ.get("MODEL_PRECISION", "auto"),
                            torch.cuda.is_bf16_supported(including_emulation=False),
                            torch.cuda.get_device_capability(0), free / 2**30)
    print(f"{torch.cuda.get_device_name(0)} · {free / 2**30:.2f} GiB free · selected {result}")
    print(f"COLAB_SELECTED_PROFILE={result}")
