import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from generation.load_model_v4_large import load_model_v4_large
from generation.generate import generate

def main():
    model, tokenizer, device = load_model_v4_large("best.pt")
    
    test_queries = [
        "hi",
        "Hello!",
        "Who are you?",
        "What is Python?",
        "Tell me a joke.",
        "Calculate 5 plus 3.",
    ]
    
    print("\n" + "="*60)
    print("V4-LARGE LIVE INFERENCE SAMPLES (STEP 3000 CHECKPOINT)")
    print("="*60 + "\n")
    
    for q in test_queries:
        prompt_text = (
            f"<|system|>You are MiniGPT, a polite and helpful assistant.<|endofturn|>"
            f"<|user|>{q}<|endofturn|>"
            f"<|assistant|>"
        )
        encoded = tokenizer.encode(prompt_text)
        input_ids = torch.tensor([encoded.ids], dtype=torch.long, device=device)
        
        with torch.inference_mode():
            output_ids = generate(
                model=model,
                input_ids=input_ids,
                max_new_tokens=45,
                temperature=0.4,
                top_k=30,
                repetition_penalty=1.15,
                eos_token_id=4,
            )
            
        new_tokens = output_ids[0].tolist()[input_ids.shape[1]:]
        clean = [t for t in new_tokens if t not in (0, 4)]
        reply = tokenizer.decode(clean, skip_special_tokens=True).strip()
        print(f"User     : {q}")
        print(f"MiniGPT  : {reply}\n")

if __name__ == "__main__":
    main()
