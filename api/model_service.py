import os
import threading
from typing import Optional, Tuple
import torch

from generation.load_model_v5 import load_model_v5
from generation.generate import generate

from training.config_v5 import (
    USER_TOKEN as V5_USER_TOKEN,
    ASSISTANT_TOKEN as V5_ASSISTANT_TOKEN,
    END_OF_TURN_TOKEN as V5_END_OF_TURN_TOKEN,
    END_OF_TURN_TOKEN_ID as V5_END_OF_TURN_TOKEN_ID,
    END_OF_TEXT_TOKEN_ID as V5_END_OF_TEXT_TOKEN_ID,
)


class ModelService:
    def __init__(self, checkpoint_name: str = "best.pt"):
        self.checkpoint_name = checkpoint_name
        self.model_v5 = None
        self.tokenizer_v5 = None
        self.device = None
        self.model_version = "v5"
        self._lock = threading.Lock()
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self.model_v5 is not None

    def load(self) -> None:
        """Load MiniGPT V5 into memory at startup."""
        if self._loaded:
            return

        self.model_v5, self.tokenizer_v5, self.device = load_model_v5(
            checkpoint_name=self.checkpoint_name
        )
        print(">>> [MODEL SERVICE] MiniGPT V5 (35.8M) loaded successfully.")
        self.model_version = "v5"
        self._loaded = True

    def _run_inference(
        self,
        prompt: str,
        model_version: str = "v5",
        max_new_tokens: int = 80,
        temperature: float = 0.6,
        top_k: Optional[int] = 40,
        repetition_penalty: float = 1.15,
    ) -> Tuple[str, str]:
        """Synchronous inference execution inside torch.inference_mode()."""
        if not self.is_loaded:
            raise RuntimeError("No model is loaded.")

        model = self.model_v5
        tokenizer = self.tokenizer_v5
        model_name = "MiniGPT V5 (35.8M Foundation)"

        prompt_text = (
            f"{V5_USER_TOKEN}{prompt.strip()}{V5_END_OF_TURN_TOKEN}"
            f"{V5_ASSISTANT_TOKEN}"
        )
        encoded = tokenizer.encode(prompt_text)
        input_ids = torch.tensor([encoded.ids], dtype=torch.long, device=self.device)

        try:
            with torch.inference_mode():
                output_ids = generate(
                    model=model,
                    input_ids=input_ids,
                    max_new_tokens=min(max_new_tokens, 128),
                    temperature=temperature,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    eos_token_id=V5_END_OF_TURN_TOKEN_ID,
                )

            generated_ids = output_ids[0].tolist()
            new_tokens = generated_ids[input_ids.shape[1] :]

            clean_tokens = []
            for tid in new_tokens:
                if tid in [V5_END_OF_TURN_TOKEN_ID, V5_END_OF_TEXT_TOKEN_ID]:
                    break
                clean_tokens.append(tid)

            response_text = tokenizer.decode(clean_tokens, skip_special_tokens=True).strip()
            if not response_text:
                response_text = "I am processing your question based on my knowledge."
            return response_text, model_name

        except RuntimeError as run_err:
            if "out of memory" in str(run_err).lower() and self.device and self.device.type == "cuda":
                torch.cuda.empty_cache()
                raise RuntimeError("CUDA Out of Memory during generation.") from run_err
            raise

    async def generate_text(
        self,
        prompt: str,
        model_version: str = "v5",
        max_new_tokens: int = 80,
        temperature: float = 0.6,
        top_k: Optional[int] = 40,
        repetition_penalty: float = 1.15,
    ) -> Tuple[str, str]:
        """Asynchronous wrapper serializing inference requests."""
        if not self.is_loaded:
            raise RuntimeError("MiniGPT model is not loaded.")

        with self._lock:
            return self._run_inference(
                prompt=prompt,
                model_version=model_version,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
            )


# Singleton instance
model_service = ModelService(checkpoint_name="best.pt")
