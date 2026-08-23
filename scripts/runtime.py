"""CUDA vs CPU helpers for train / infer / eval.

RTX 30-series (including 3050) is Ampere: bf16 is supported.
SmolLM2 is a Llama transformer; use SDPA on GPU.
"""

from __future__ import annotations

import os
import shutil

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def cuda_ok() -> bool:
    return torch.cuda.is_available()


def require_cuda() -> torch.device:
    """Fail hard if CUDA is missing. This project never trains or infers on CPU."""
    if not cuda_ok():
        raise SystemExit("CUDA is not available. GPU-only: install a CUDA PyTorch build.")
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    if device.type != "cuda":
        raise SystemExit("Refusing to run on CPU. GPU is required.")
    return device


def describe_device() -> str:
    require_cuda()
    props = torch.cuda.get_device_properties(0)
    gib = props.total_memory / (1024**3)
    return f"cuda:0 ({props.name}, {gib:.1f} GiB)"


def assert_on_cuda(model, what: str = "model") -> None:
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise SystemExit(f"{what} is on {device}, not CUDA. Refusing CPU.")
    allocated = torch.cuda.memory_allocated() / (1024**3)
    print(f"{what} device: {device}  VRAM allocated: {allocated:.2f} GiB")


def skip_native_triton_without_c_compiler() -> None:
    """Disable PyTorch native Triton kernels when gcc/clang is missing.

    Torch 2.13 routes some matmuls (RoPE outer product) through
    Triton, which JIT-compiles a CUDA driver and raises:
    RuntimeError: Failed to find C compiler.
    Stock CUDA kernels still work; they just skip that Triton path.
    """
    cc = os.environ.get("CC")
    candidates = [cc] if cc else ["gcc", "clang", "cc"]
    if any(shutil.which(name) for name in candidates if name):
        return
    os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"
    from torch._native.triton_utils import deregister_op_overrides

    deregister_op_overrides()
    print(
        "No C compiler on PATH; skipped PyTorch native Triton kernels. "
        "Install build-essential (gcc) for the faster path."
    )


def configure_cuda() -> torch.device:
    device = require_cuda()
    skip_native_triton_without_c_compiler()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return device


def training_precision() -> dict:
    """SFTConfig mixed-precision flags. Master weights stay fp32. GPU only."""
    require_cuda()
    if torch.cuda.is_bf16_supported():
        return {"bf16": True, "fp16": False, "use_cpu": False}
    return {"bf16": False, "fp16": True, "use_cpu": False}


def inference_dtype() -> torch.dtype:
    require_cuda()
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def load_tokenizer(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm(model_id: str, dtype: torch.dtype, device: torch.device):
    kwargs = {"low_cpu_mem_usage": True, "attn_implementation": "sdpa"}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=dtype, **kwargs
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=dtype, low_cpu_mem_usage=True
            )
    except ValueError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, low_cpu_mem_usage=True
        )
    if device.type != "cuda":
        raise SystemExit(f"Refusing to load model on {device}. GPU-only.")
    model.to(device)
    assert_on_cuda(model)
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = model.config.eos_token_id
    return model


def to_device(batch, device: torch.device):
    if hasattr(batch, "to"):
        return batch.to(device)
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}
