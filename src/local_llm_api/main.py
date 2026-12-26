import logging
import platform
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import torch
import transformers
from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

MODEL_ID = "distilgpt2"
DEVICE = "cpu"  # Explicitly CPU-only so this runs identically on Windows & macOS
MODEL_CACHE_DIR = Path(__file__).resolve().parents[2] / "models"
ml_models: dict = {}


def _get_cache_size_mb(cache_dir: Path) -> float | None:
    """Return total size of downloaded model files in MB, if available."""
    if not cache_dir.exists():
        return None
    total_bytes = sum(
        f.stat().st_size
        for f in cache_dir.rglob("*")
        if f.is_file() and f.name != ".gitkeep"
    )
    return round(total_bytes / (1024 * 1024), 1) if total_bytes > 0 else None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model and tokenizer once at startup and release them on shutdown."""
    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"Loading {MODEL_ID} on {DEVICE} (cache: {MODEL_CACHE_DIR})... "
        "(first run downloads ~330 MB)"
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=MODEL_CACHE_DIR)
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, cache_dir=MODEL_CACHE_DIR)
        model.to(DEVICE)
        model.eval()

        ml_models["tokenizer"] = tokenizer
        ml_models["model"] = model
        print("Model loaded and ready.")
    except Exception as exc:
        logger.exception("Failed to load model %s", MODEL_ID)
        raise RuntimeError(f"Failed to load model '{MODEL_ID}': {exc}") from exc

    yield
    ml_models.clear()


app = FastAPI(
    title="Local LLM API (CPU-Friendly)",
    description=(
        "A beginner-friendly FastAPI wrapper around DistilGPT-2 running locally on CPU. "
        "Works on both Windows and macOS."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


GENERATE_EXAMPLES = {
    "tech_sentence": {
        "summary": "Tech sentence completion",
        "description": "Default creative sampling on a software engineering prompt.",
        "value": {
            "prompt": "Software engineers who learn AI will",
            "max_new_tokens": 40,
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 50,
            "do_sample": True,
            "num_return_sequences": 1,
            "return_full_text": True,
            "stop_at_newline": True,
        },
    },
    "creative_story": {
        "summary": "Creative story starter",
        "description": "Higher temperature for more imaginative continuations.",
        "value": {
            "prompt": "Once upon a time in a quiet server room,",
            "max_new_tokens": 60,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 50,
            "do_sample": True,
            "num_return_sequences": 1,
            "return_full_text": True,
            "stop_at_newline": False,
        },
    },
    "compare_three": {
        "summary": "Compare 3 probabilistic outputs",
        "description": "Generate 3 different continuations with a fixed seed for reproducibility.",
        "value": {
            "prompt": "In the future, running small language models on laptops will",
            "max_new_tokens": 35,
            "temperature": 0.8,
            "do_sample": True,
            "num_return_sequences": 3,
            "seed": 42,
            "return_full_text": False,
            "stop_at_newline": True,
        },
    },
    "greedy_deterministic": {
        "summary": "Greedy mode (most likely next word)",
        "description": "Turn off sampling to always pick the highest-probability next token.",
        "value": {
            "prompt": "The most important lesson I learned while building APIs is",
            "max_new_tokens": 30,
            "do_sample": False,
            "num_return_sequences": 1,
            "return_full_text": True,
            "stop_at_newline": True,
        },
    },
}


class GenerateRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        description="The starting text for the model to continue (sentence completion).",
        examples=["Software engineers who learn AI will"],
    )
    max_new_tokens: int = Field(
        default=40,
        ge=1,
        le=150,
        description="Maximum number of new tokens to generate (1 to 150).",
    )
    do_sample: bool = Field(
        default=True,
        description=(
            "If true, sample probabilistically using temperature/top_p/top_k. "
            "If false, use greedy decoding (always pick the single most likely next token)."
        ),
    )
    temperature: float = Field(
        default=0.7,
        ge=0.1,
        le=1.5,
        description="Controls randomness when do_sample=true: lower = predictable, higher = creative.",
    )
    top_p: float = Field(
        default=0.95,
        ge=0.05,
        le=1.0,
        description="Nucleus sampling: sample from the smallest set of tokens whose probabilities sum to top_p.",
    )
    top_k: int = Field(
        default=50,
        ge=0,
        le=500,
        description="Top-k sampling: restrict sampling to the top k most likely tokens (0 disables).",
    )
    num_return_sequences: int = Field(
        default=1,
        ge=1,
        le=3,
        description="Generate 1 to 3 different continuations (must be 1 when do_sample=false).",
    )
    seed: int | None = Field(
        default=None,
        description="Optional random seed for reproducible outputs.",
    )
    return_full_text: bool = Field(
        default=True,
        description="If true, include the original prompt in each output; if false, return only the new continuation.",
    )
    stop_at_newline: bool = Field(
        default=False,
        description="If true, trim each continuation at the first newline for cleaner single-paragraph demos.",
    )


class GenerateResponse(BaseModel):
    model: str = Field(..., description="Hugging Face model identifier used for generation.")
    device: str = Field(..., description="Compute device used for inference (always 'cpu').")
    prompt: str = Field(..., description="Original input prompt.")
    outputs: list[str] = Field(..., description="Generated text continuations.")
    prompt_tokens: int = Field(..., description="Number of tokens in the input prompt.")
    generated_tokens: int = Field(..., description="Total number of new tokens generated across all outputs.")
    latency_seconds: float = Field(..., description="Wall-clock time spent generating text.")
    tokens_per_second: float = Field(..., description="Generation throughput in tokens per second.")


class NextTokensRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        description="Text prefix to inspect next-token probabilities for.",
        examples=["Software engineers who learn AI will"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="How many top candidate next tokens to return (1 to 20).",
    )


class TokenCandidate(BaseModel):
    token: str = Field(..., description="Decoded text of the candidate token.")
    token_id: int = Field(..., description="Numeric vocabulary ID of the token.")
    probability: float = Field(..., description="Probability between 0 and 1.")
    percentage: str = Field(..., description="Human-readable probability percentage.")


class NextTokensResponse(BaseModel):
    model: str
    prompt: str
    prompt_tokens: int
    candidates: list[TokenCandidate]


@app.get("/health", tags=["System"], summary="Check server and model readiness")
def health_check():
    return {
        "status": "ok",
        "model_loaded": "model" in ml_models and "tokenizer" in ml_models,
        "device": DEVICE,
    }


@app.get("/model-info", tags=["System"], summary="Get live model architecture and environment info")
def model_info():
    model = ml_models.get("model")
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Check server startup logs and try again.",
        )

    config = model.config
    param_count = sum(p.numel() for p in model.parameters())
    cache_size_mb = _get_cache_size_mb(MODEL_CACHE_DIR)

    return {
        "model_id": MODEL_ID,
        "type": "Base text-completion model (not instruction/chat-tuned)",
        "parameters": param_count,
        "parameters_human": f"{param_count / 1_000_000:.1f}M",
        "layers": getattr(config, "n_layer", None),
        "attention_heads": getattr(config, "n_head", None),
        "hidden_size": getattr(config, "n_embd", None),
        "max_context_tokens": getattr(config, "n_positions", 1024),
        "vocab_size": getattr(config, "vocab_size", None),
        "cache_disk_size_mb": cache_size_mb,
        "device": DEVICE,
        "environment": {
            "os": platform.system(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        },
    }


@app.post(
    "/generate",
    response_model=GenerateResponse,
    tags=["Inference"],
    summary="Generate text continuations from a prompt",
)
def generate_text(
    req: Annotated[GenerateRequest, Body(openapi_examples=GENERATE_EXAMPLES)],
):
    model = ml_models.get("model")
    tokenizer = ml_models.get("tokenizer")
    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Check server startup logs and try again.",
        )

    if not req.do_sample and req.num_return_sequences > 1:
        raise HTTPException(
            status_code=422,
            detail="num_return_sequences must be 1 when do_sample is false (greedy decoding).",
        )

    inputs = tokenizer(req.prompt, return_tensors="pt")
    prompt_tokens = int(inputs["input_ids"].shape[1])
    max_context = int(getattr(model.config, "n_positions", 1024))

    if prompt_tokens + req.max_new_tokens > max_context:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Prompt ({prompt_tokens} tokens) + max_new_tokens ({req.max_new_tokens}) "
                f"exceeds {MODEL_ID}'s context window of {max_context} tokens."
            ),
        )

    generate_kwargs: dict = {
        "max_new_tokens": req.max_new_tokens,
        "do_sample": req.do_sample,
        "num_return_sequences": req.num_return_sequences,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if req.do_sample:
        generate_kwargs["temperature"] = req.temperature
        generate_kwargs["top_p"] = req.top_p
        generate_kwargs["top_k"] = req.top_k

    start = time.perf_counter()
    try:
        if req.seed is not None:
            torch.manual_seed(req.seed)

        with torch.no_grad():
            output_ids = model.generate(**inputs, **generate_kwargs)
    except Exception as exc:
        logger.exception("Text generation failed")
        raise HTTPException(
            status_code=500,
            detail="Text generation failed. Please check the server logs.",
        ) from exc

    elapsed = time.perf_counter() - start
    latency = round(elapsed, 2)

    outputs: list[str] = []
    total_generated_tokens = 0
    for seq in output_ids:
        new_token_ids = seq[prompt_tokens:]
        total_generated_tokens += int(new_token_ids.shape[0])
        continuation = tokenizer.decode(new_token_ids, skip_special_tokens=True)

        if req.stop_at_newline and "\n" in continuation:
            continuation = continuation.split("\n", 1)[0]
        continuation = continuation.rstrip("\n")

        if req.return_full_text:
            outputs.append(f"{req.prompt}{continuation}")
        else:
            outputs.append(continuation)

    tokens_per_second = round(total_generated_tokens / elapsed, 1) if elapsed > 0 else 0.0

    return GenerateResponse(
        model=MODEL_ID,
        device=DEVICE,
        prompt=req.prompt,
        outputs=outputs,
        prompt_tokens=prompt_tokens,
        generated_tokens=total_generated_tokens,
        latency_seconds=latency,
        tokens_per_second=tokens_per_second,
    )


@app.post(
    "/next-tokens",
    response_model=NextTokensResponse,
    tags=["Inference"],
    summary="Inspect top candidate next tokens and their probabilities",
)
def next_tokens(req: NextTokensRequest):
    model = ml_models.get("model")
    tokenizer = ml_models.get("tokenizer")
    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Check server startup logs and try again.",
        )

    inputs = tokenizer(req.prompt, return_tensors="pt")
    prompt_tokens = int(inputs["input_ids"].shape[1])
    max_context = int(getattr(model.config, "n_positions", 1024))

    if prompt_tokens > max_context:
        raise HTTPException(
            status_code=422,
            detail=f"Prompt ({prompt_tokens} tokens) exceeds {MODEL_ID}'s context window of {max_context} tokens.",
        )

    try:
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, :]
            probs = torch.softmax(logits, dim=-1)
            top_probs, top_ids = torch.topk(probs, k=req.top_k)
    except Exception as exc:
        logger.exception("Next-token prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Next-token prediction failed. Please check the server logs.",
        ) from exc

    candidates = [
        TokenCandidate(
            token=tokenizer.decode([int(tid)]),
            token_id=int(tid),
            probability=round(float(prob), 4),
            percentage=f"{float(prob) * 100:.2f}%",
        )
        for prob, tid in zip(top_probs, top_ids)
    ]

    return NextTokensResponse(
        model=MODEL_ID,
        prompt=req.prompt,
        prompt_tokens=prompt_tokens,
        candidates=candidates,
    )
