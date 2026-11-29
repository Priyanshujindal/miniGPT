"""
Hugging Face Spaces (Gradio SDK + ZeroGPU) entrypoint for MiniGPT V5.
Uses demo.launch() for full ZeroGPU compatibility while exposing
FastAPI endpoints '/api/health' and '/api/chat' for the Vercel React frontend.
"""

import os
import sys
from pathlib import Path

# Ensure V5-only lightweight deployment mode
os.environ.setdefault("DEPLOY_V5_ONLY", "true")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import asyncio
import gradio as gr

try:
    import spaces
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(fn=None, **kwargs):
            return fn if fn is not None else (lambda f: f)
    spaces = _DummySpaces()

from api.main import app as fastapi_app
from api.model_service import model_service

# Load MiniGPT V5 once at startup
if not model_service.is_loaded:
    model_service.load()


@spaces.GPU
def gradio_chat(message: str, temperature: float, max_new_tokens: int, top_k: int, repetition_penalty: float):
    if not message or not message.strip():
        return "Please enter a prompt."
    if not model_service.is_loaded:
        model_service.load()
    response_text, _ = asyncio.run(
        model_service.generate_text(
            prompt=message.strip(),
            model_version="v5",
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_k=int(top_k),
            repetition_penalty=float(repetition_penalty),
        )
    )
    return response_text


demo = gr.Interface(
    fn=gradio_chat,
    inputs=[
        gr.Textbox(label="Prompt", placeholder="Ask MiniGPT V5 anything (e.g., What is Python?)"),
        gr.Slider(0.1, 1.5, value=0.6, step=0.05, label="Temperature"),
        gr.Slider(16, 128, value=80, step=8, label="Max New Tokens"),
        gr.Slider(1, 100, value=40, step=1, label="Top-K"),
        gr.Slider(1.0, 1.5, value=1.15, step=0.05, label="Repetition Penalty"),
    ],
    outputs=gr.Textbox(label="MiniGPT V5 Response"),
    title="MiniGPT V5 (35.85M Parameters)",
    description="From-scratch GPT pretrained on Simple English Wikipedia (~80M tokens) and fine-tuned on 50k+ dialogues. API endpoints available at /api/health and /api/chat.",
)

if __name__ == "__main__":
    # Launch via Gradio (handles ZeroGPU + port binding automatically)
    launched = demo.launch(server_name="0.0.0.0", prevent_thread_lock=True)
    gradio_app = getattr(demo, "app", None) or launched[0]

    # Prepend FastAPI /api/* routes BEFORE Gradio's catch-all SPA route
    api_routes = [r for r in fastapi_app.router.routes if getattr(r, "path", "").startswith("/api")]
    gradio_app.router.routes = api_routes + list(gradio_app.router.routes)

    demo.block_thread()
