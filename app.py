"""
Hugging Face Spaces (Gradio SDK) entrypoint for MiniGPT V5.
Runs MiniGPT V5 (35.85M) on CPU so inference never consumes ZeroGPU quota,
while keeping a @spaces.GPU helper to satisfy ZeroGPU Space startup checks.
Exposes /gradio_api/call/gradio_chat for the Vercel React frontend.
"""

import asyncio
import os
import sys
from pathlib import Path

# Ensure V5-only lightweight deployment mode
os.environ.setdefault("DEPLOY_V5_ONLY", "true")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

# Load MiniGPT V5 once at startup on CPU
if not model_service.is_loaded:
    model_service.load()


@spaces.GPU
def check_gpu():
    """Satisfies ZeroGPU startup check without burning GPU quota on chat requests."""
    return "ZeroGPU ready"


def gradio_chat(
    message: str,
    temperature: float = 0.6,
    max_new_tokens: int = 80,
    top_k: int = 40,
    repetition_penalty: float = 1.15,
):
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


with gr.Blocks(title="MiniGPT V5 (35.85M Parameters)") as demo:
    gr.Markdown("# MiniGPT V5 (35.85M Parameters)")
    gr.Markdown(
        "From-scratch GPT pretrained on Simple English Wikipedia (~80M tokens) "
        "and fine-tuned on 50k+ dialogues."
    )

    with gr.Row():
        with gr.Column():
            msg_input = gr.Textbox(
                label="Prompt",
                placeholder="Ask MiniGPT V5 anything (e.g., What is Python?)",
            )
            temp_slider = gr.Slider(0.1, 1.5, value=0.6, step=0.05, label="Temperature")
            tokens_slider = gr.Slider(16, 128, value=80, step=8, label="Max New Tokens")
            topk_slider = gr.Slider(1, 100, value=40, step=1, label="Top-K")
            rep_slider = gr.Slider(1.0, 1.5, value=1.15, step=0.05, label="Repetition Penalty")
            submit_btn = gr.Button("Generate", variant="primary")

        with gr.Column():
            output_box = gr.Textbox(label="MiniGPT V5 Response", lines=8)

    submit_btn.click(
        fn=gradio_chat,
        inputs=[msg_input, temp_slider, tokens_slider, topk_slider, rep_slider],
        outputs=output_box,
        api_name="gradio_chat",
    )

    with gr.Accordion("Hardware Status", open=False):
        gpu_btn = gr.Button("Check ZeroGPU")
        gpu_out = gr.Textbox(label="Status")
        gpu_btn.click(fn=check_gpu, outputs=gpu_out, api_name="check_gpu")


if __name__ == "__main__":
    launched = demo.launch(server_name="0.0.0.0", prevent_thread_lock=True)
    gradio_app = getattr(demo, "app", None) or launched[0]
    api_routes = [r for r in fastapi_app.router.routes if getattr(r, "path", "").startswith("/api")]
    gradio_app.router.routes = api_routes + list(gradio_app.router.routes)
    demo.block_thread()
