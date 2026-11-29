import os
import threading
from typing import Optional, Tuple
import torch

from generation.load_model_v5 import load_model_v5
from generation.load_model_v4_large import load_model_v4_large
from generation.load_model_v4 import load_model_v4
from generation.load_model_v3 import load_model_v3
from generation.generate import generate

from training.config_v5 import (
    USER_TOKEN as V5_USER_TOKEN,
    ASSISTANT_TOKEN as V5_ASSISTANT_TOKEN,
    END_OF_TURN_TOKEN as V5_END_OF_TURN_TOKEN,
    END_OF_TEXT_TOKEN as V5_END_OF_TEXT_TOKEN,
    END_OF_TURN_TOKEN_ID as V5_END_OF_TURN_TOKEN_ID,
    END_OF_TEXT_TOKEN_ID as V5_END_OF_TEXT_TOKEN_ID,
    BLOCK_SIZE as V5_BLOCK_SIZE,
)
from training.config_v4_large import (
    SYSTEM_TOKEN as V4L_SYSTEM_TOKEN,
    USER_TOKEN as V4L_USER_TOKEN,
    ASSISTANT_TOKEN as V4L_ASSISTANT_TOKEN,
    END_OF_TURN_TOKEN as V4L_END_OF_TURN_TOKEN,
    END_OF_TURN_TOKEN_ID as V4L_END_OF_TURN_TOKEN_ID,
    END_TOKEN_ID as V4L_END_TOKEN_ID,
    BLOCK_SIZE as V4L_BLOCK_SIZE,
)
from training.config_v4 import (
    SYSTEM_TOKEN as V4_SYSTEM_TOKEN,
    USER_TOKEN as V4_USER_TOKEN,
    ASSISTANT_TOKEN as V4_ASSISTANT_TOKEN,
    END_OF_TURN_TOKEN as V4_END_OF_TURN_TOKEN,
    END_OF_TURN_TOKEN_ID as V4_END_OF_TURN_TOKEN_ID,
    END_TOKEN_ID as V4_END_TOKEN_ID,
    BLOCK_SIZE as V4_BLOCK_SIZE,
)
from training.config_v3 import (
    EOS_TOKEN_ID as V3_EOS_TOKEN_ID,
    BLOCK_SIZE as V3_BLOCK_SIZE,
)


class ModelService:
    def __init__(self, checkpoint_name: str = "best.pt"):
        self.checkpoint_name = checkpoint_name
        self.model_v5 = None
        self.tokenizer_v5 = None
        self.model_v4_large = None
        self.tokenizer_v4_large = None
        self.model_v4 = None
        self.tokenizer_v4 = None
        self.model_v3 = None
        self.tokenizer_v3 = None
        self.device = None
        self.model_version = "v5"
        self._lock = threading.Lock()
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and (
            self.model_v5 is not None
            or self.model_v4_large is not None
            or self.model_v4 is not None
            or self.model_v3 is not None
        )

    def load(self) -> None:
        """Load available models into memory at startup."""
        if self._loaded:
            return

        deploy_v5_only = os.getenv("DEPLOY_V5_ONLY", "false").lower() in ("1", "true", "yes")

        # 1. Attempt loading MiniGPT V5 (~35.8M Parameters, Wikipedia Pretrain + SFT)
        try:
            self.model_v5, self.tokenizer_v5, self.device = load_model_v5(
                checkpoint_name=self.checkpoint_name
            )
            print(">>> [MODEL SERVICE] MiniGPT V5 (35.8M) loaded successfully.")
        except Exception as e:
            print(f">>> [MODEL SERVICE] Notice: MiniGPT V5 not loaded: {e}")

        if not deploy_v5_only:
            # 2. Attempt loading MiniGPT V4-Large (~12.3M Parameters, 50k dataset)
            try:
                self.model_v4_large, self.tokenizer_v4_large, self.device = load_model_v4_large(
                    checkpoint_name=self.checkpoint_name
                )
                print(">>> [MODEL SERVICE] MiniGPT V4-Large (12.3M) loaded successfully.")
            except Exception as e:
                print(f">>> [MODEL SERVICE] Notice: MiniGPT V4-Large not loaded: {e}")

            # 3. Attempt loading MiniGPT V4-Base (3.72M Parameters, Transfer)
            try:
                self.model_v4, self.tokenizer_v4, self.device = load_model_v4(
                    model_type="transfer",
                    checkpoint_name=self.checkpoint_name,
                )
                print(">>> [MODEL SERVICE] MiniGPT V4-Base loaded successfully.")
            except Exception as e:
                print(f">>> [MODEL SERVICE] Notice: MiniGPT V4-Base not loaded: {e}")

            # 4. Attempt loading MiniGPT V3 (Storyteller)
            try:
                self.model_v3, self.tokenizer_v3, self.device = load_model_v3(
                    checkpoint_name=self.checkpoint_name
                )
                print(">>> [MODEL SERVICE] MiniGPT V3 loaded successfully.")
            except Exception as e:
                print(f">>> [MODEL SERVICE] Notice: MiniGPT V3 not loaded: {e}")
        else:
            print(">>> [MODEL SERVICE] DEPLOY_V5_ONLY=true: Skipping V4-Large, V4-Base, and V3.")

        if (
            self.model_v5 is None
            and self.model_v4_large is None
            and self.model_v4 is None
            and self.model_v3 is None
        ):
            self._loaded = False
            raise RuntimeError("No MiniGPT model checkpoint could be loaded.")

        if self.model_v5 is not None:
            self.model_version = "v5"
        elif self.model_v4_large is not None:
            self.model_version = "v4_large"
        elif self.model_v4 is not None:
            self.model_version = "v4"
        else:
            self.model_version = "v3"

        self._loaded = True

    def _run_inference(
        self,
        prompt: str,
        model_version: str = "v4_large",
        max_new_tokens: int = 80,
        temperature: float = 0.6,
        top_k: Optional[int] = 40,
        repetition_penalty: float = 1.15,
    ) -> Tuple[str, str]:
        """Synchronous inference execution inside torch.inference_mode()."""
        if not self.is_loaded:
            raise RuntimeError("No model is loaded.")

        # Determine target model variant
        req_ver = model_version.lower()
        use_v5 = (req_ver in ["v5", "v5_sft", "v5_large"] and self.model_v5 is not None)
        use_v4_large = (req_ver in ["v4_large", "v4-large", "large"] and self.model_v4_large is not None)

        if use_v5:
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

        elif use_v4_large or (self.model_v4_large is not None and not use_v5):
            model = self.model_v4_large
            tokenizer = self.tokenizer_v4_large
            model_name = "MiniGPT V4-Large (12.3M)"

            prompt_text = (
                f"{V4L_SYSTEM_TOKEN}You are MiniGPT, a polite and helpful assistant.{V4L_END_OF_TURN_TOKEN}"
                f"{V4L_USER_TOKEN}{prompt.strip()}{V4L_END_OF_TURN_TOKEN}"
                f"{V4L_ASSISTANT_TOKEN}"
            )
            encoded = tokenizer.encode(prompt_text)
            token_count = len(encoded.ids)

            if token_count > (V4L_BLOCK_SIZE - 40):
                prompt_text = f"{V4L_USER_TOKEN}{prompt.strip()}{V4L_END_OF_TURN_TOKEN}{V4L_ASSISTANT_TOKEN}"
                encoded = tokenizer.encode(prompt_text)

            input_ids = torch.tensor([encoded.ids], dtype=torch.long, device=self.device)

            try:
                with torch.inference_mode():
                    output_ids = generate(
                        model=model,
                        input_ids=input_ids,
                        max_new_tokens=min(max_new_tokens, 120),
                        temperature=temperature,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        eos_token_id=V4L_END_OF_TURN_TOKEN_ID,
                    )

                generated_ids = output_ids[0].tolist()
                new_tokens = generated_ids[input_ids.shape[1] :]

                clean_tokens = []
                for tid in new_tokens:
                    if tid in [V4L_END_OF_TURN_TOKEN_ID, V4L_END_TOKEN_ID]:
                        break
                    clean_tokens.append(tid)

                response_text = tokenizer.decode(clean_tokens, skip_special_tokens=True).strip()
                if not response_text:
                    response_text = "I am not sure how to answer that yet."
                return response_text, model_name

            except RuntimeError as run_err:
                if "out of memory" in str(run_err).lower() and self.device and self.device.type == "cuda":
                    torch.cuda.empty_cache()
                    raise RuntimeError("CUDA Out of Memory during generation.") from run_err
                raise

        elif req_ver in ["v4_base", "v4"] and self.model_v4 is not None:
            # MiniGPT V4-Base (3.7M)
            model = self.model_v4
            tokenizer = self.tokenizer_v4
            model_name = "MiniGPT V4-Base"

            prompt_text = (
                f"{V4_SYSTEM_TOKEN}You are MiniGPT, a polite and helpful assistant.{V4_END_OF_TURN_TOKEN}"
                f"{V4_USER_TOKEN}{prompt.strip()}{V4_END_OF_TURN_TOKEN}"
                f"{V4_ASSISTANT_TOKEN}"
            )
            encoded = tokenizer.encode(prompt_text)
            input_ids = torch.tensor([encoded.ids], dtype=torch.long, device=self.device)

            with torch.inference_mode():
                output_ids = generate(
                    model=model,
                    input_ids=input_ids,
                    max_new_tokens=min(max_new_tokens, 80),
                    temperature=temperature,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    eos_token_id=V4_END_OF_TURN_TOKEN_ID,
                )

            generated_ids = output_ids[0].tolist()
            new_tokens = generated_ids[input_ids.shape[1] :]
            clean_tokens = [tid for tid in new_tokens if tid not in [V4_END_OF_TURN_TOKEN_ID, V4_END_TOKEN_ID]]
            response_text = tokenizer.decode(clean_tokens, skip_special_tokens=True).strip()
            return response_text or "Hello!", model_name

        else:
            # MiniGPT V3 Storyteller
            model = self.model_v3
            tokenizer = self.tokenizer_v3
            model_name = "MiniGPT V3"

            encoded = tokenizer.encode(prompt)
            input_ids = torch.tensor([encoded.ids], dtype=torch.long, device=self.device)

            with torch.inference_mode():
                output_ids = generate(
                    model=model,
                    input_ids=input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    eos_token_id=V3_EOS_TOKEN_ID,
                )

            generated_ids = output_ids[0].tolist()
            new_tokens = generated_ids[input_ids.shape[1] :]
            if V3_EOS_TOKEN_ID in new_tokens:
                new_tokens = new_tokens[: new_tokens.index(V3_EOS_TOKEN_ID)]
            return tokenizer.decode(new_tokens).strip(), model_name

    async def generate_text(
        self,
        prompt: str,
        model_version: str = "v4_large",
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
