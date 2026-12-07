"""Local instruction-tuned language model (Qwen2.5-0.5B-Instruct on CPU), greedy decoding."""
from functools import cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID, MODEL_REVISION = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"


@cache
def _load():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, dtype=torch.float32).eval()
    return tokenizer, model


def generate(prompt: str, max_new_tokens: int = 128) -> str:
    """One user turn through the chat template; deterministic greedy decoding (do_sample=False)."""
    tokenizer, model = _load()
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None)
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
