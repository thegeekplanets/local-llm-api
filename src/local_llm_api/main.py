import platform
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

MODEL_ID = "distilgpt2"
DEVICE = "cpu"  # Explicitly CPU-only so this runs identically on Windows & macOS
MODEL_CACHE_DIR = Path(__file__).resolve().parents[2] / "models"
ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"Loading {MODEL_ID} on {DEVICE} (cache: {MODEL_CACHE_DIR})... "
        "(first run downloads ~330 MB)"
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=MODEL_CACHE_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, cache_dir=MODEL_CACHE_DIR)

    # Load once at startup rather than on every API request
    ml_models["generator"] = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=DEVICE,
    )
    print("Model loaded and ready.")
    yield
    ml_models.clear()


app = FastAPI(
    title="Local LLM API (CPU-Friendly)",
    description=(
        "A beginner-friendly FastAPI wrapper around DistilGPT-2 running locally on CPU. "
        "Works on both Windows and macOS."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., example="Software engineers who learn AI will")
    max_new_tokens: int = Field(
        default=40,
        ge=1,
        le=150,
        description="Roughly how long the generated continuation should be.",
    )
    temperature: float = Field(
        default=0.7,
        ge=0.1,
        le=1.5,
        description="Lower = more predictable, higher = more creative.",
    )
    num_return_sequences: int = Field(
        default=1,
        ge=1,
        le=3,
        description="Generate 1 to 3 different continuations to see probabilistic outputs.",
    )


class GenerateResponse(BaseModel):
    model: str
    device: str
    prompt: str
    outputs: list[str]
    latency_seconds: float


@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "ok",
        "model_loaded": "generator" in ml_models,
        "device": DEVICE,
    }


@app.get("/model-info", tags=["System"])
def model_info():
    return {
        "model_id": MODEL_ID,
        "type": "Base text-completion model (not instruction/chat-tuned)",
        "approx_parameters": "82M",
        "approx_disk_size_mb": 330,
        "device": DEVICE,
        "os": platform.system(),
    }


@app.post("/generate", response_model=GenerateResponse, tags=["Inference"])
def generate_text(req: GenerateRequest):
    start = time.perf_counter()
    generator = ml_models["generator"]

    results = generator(
        req.prompt,
        max_new_tokens=req.max_new_tokens,
        do_sample=True,
        temperature=req.temperature,
        num_return_sequences=req.num_return_sequences,
    )
    latency = round(time.perf_counter() - start, 2)

    return GenerateResponse(
        model=MODEL_ID,
        device=DEVICE,
        prompt=req.prompt,
        outputs=[r["generated_text"] for r in results],
        latency_seconds=latency,
    )