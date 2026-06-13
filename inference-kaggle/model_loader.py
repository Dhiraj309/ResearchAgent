from __future__ import annotations

import os
from dataclasses import dataclass
from threading import Lock, Thread
from typing import Any, Iterator

from dotenv import load_dotenv

from schemas import ChatMessage, GenerateRequest

load_dotenv()


@dataclass(frozen=True)
class ModelSettings:
    model_id: str
    hf_token: str | None
    load_in_4bit: bool
    max_new_tokens: int
    temperature: float


@dataclass
class ModelBundle:
    tokenizer: Any
    model: Any


_MODEL_BUNDLE: ModelBundle | None = None
_MODEL_LOCK = Lock()


def _env_bool(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)

    if raw_value is None:
        return default

    return raw_value.strip().lower() in {"1", "true", "yes", "y", "on"}


def get_model_settings() -> ModelSettings:
    return ModelSettings(
        model_id=os.getenv("MODEL_ID", "Qwen/Qwen2.5-7B-Instruct"),
        hf_token=os.getenv("HF_TOKEN") or None,
        load_in_4bit=_env_bool("LOAD_IN_4BIT", True),
        max_new_tokens=int(os.getenv("MAX_NEW_TOKENS", "1024")),
        temperature=float(os.getenv("TEMPERATURE", "0.2")),
    )


def is_model_loaded() -> bool:
    return _MODEL_BUNDLE is not None


def load_model() -> ModelBundle:
    global _MODEL_BUNDLE

    if _MODEL_BUNDLE is not None:
        return _MODEL_BUNDLE

    with _MODEL_LOCK:
        if _MODEL_BUNDLE is not None:
            return _MODEL_BUNDLE

        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        settings = get_model_settings()

        if settings.load_in_4bit and not torch.cuda.is_available():
            raise RuntimeError(
                "LOAD_IN_4BIT=true requires a CUDA GPU. "
                "For CPU testing, set LOAD_IN_4BIT=false and use a small model."
            )

        tokenizer = AutoTokenizer.from_pretrained(
            settings.model_id,
            token=settings.hf_token,
            trust_remote_code=True,
        )

        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        quantization_config = None
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        if settings.load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )

        model = AutoModelForCausalLM.from_pretrained(
            settings.model_id,
            token=settings.hf_token,
            device_map="auto",
            torch_dtype=torch_dtype,
            quantization_config=quantization_config,
            trust_remote_code=True,
        )

        model.eval()

        _MODEL_BUNDLE = ModelBundle(
            tokenizer=tokenizer,
            model=model,
        )

        return _MODEL_BUNDLE


def _messages_to_prompt(tokenizer: Any, messages: list[ChatMessage]) -> str:
    message_dicts = [message.model_dump() for message in messages]

    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            message_dicts,
            tokenize=False,
            add_generation_prompt=True,
        )

    lines: list[str] = []

    for message in messages:
        lines.append(f"{message.role.upper()}: {message.content}")

    lines.append("ASSISTANT:")

    return "\n".join(lines)


def _get_input_device(model: Any):
    try:
        return next(model.parameters()).device
    except StopIteration as exc:
        raise RuntimeError("Model has no parameters loaded.") from exc


def _resolve_generation_config(request: GenerateRequest) -> dict:
    settings = get_model_settings()

    max_new_tokens = request.max_new_tokens or settings.max_new_tokens
    temperature = settings.temperature if request.temperature is None else request.temperature

    do_sample = request.do_sample
    if do_sample is None:
        do_sample = temperature > 0

    return {
        "max_new_tokens": max_new_tokens,
        "temperature": max(temperature, 1e-5),
        "do_sample": do_sample,
    }


def generate(request: GenerateRequest) -> str:
    import torch

    bundle = load_model()
    tokenizer = bundle.tokenizer
    model = bundle.model

    prompt = _messages_to_prompt(tokenizer, request.messages)
    inputs = tokenizer(prompt, return_tensors="pt")

    input_device = _get_input_device(model)
    inputs = {key: value.to(input_device) for key, value in inputs.items()}

    generation_config = _resolve_generation_config(request)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            **generation_config,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    prompt_length = inputs["input_ids"].shape[-1]
    new_tokens = output_ids[0][prompt_length:]

    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def generate_stream(request: GenerateRequest) -> Iterator[str]:
    from transformers import TextIteratorStreamer

    bundle = load_model()
    tokenizer = bundle.tokenizer
    model = bundle.model

    prompt = _messages_to_prompt(tokenizer, request.messages)
    inputs = tokenizer(prompt, return_tensors="pt")

    input_device = _get_input_device(model)
    inputs = {key: value.to(input_device) for key, value in inputs.items()}

    generation_config = _resolve_generation_config(request)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
        timeout=60.0,
    )

    generation_kwargs = {
        **inputs,
        **generation_config,
        "streamer": streamer,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    for text in streamer:
        if text:
            yield text

    thread.join()
