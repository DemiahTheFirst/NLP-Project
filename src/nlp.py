"""Loads the three models once and exposes generate, the embeddings and the sentiment classifier."""

from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

import config

embeddings = HuggingFaceEmbeddings(
    model_name=config.EMBEDDING_MODEL,
    encode_kwargs={"normalize_embeddings": True},
)

classifier = pipeline("sentiment-analysis", model=config.SENTIMENT_MODEL, truncation=True)

_tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL)
_model = AutoModelForCausalLM.from_pretrained(
    config.LLM_MODEL, dtype="auto", device_map="auto"
)


def generate(system_prompt, user_prompt):
    """Greedy completion from Qwen3 for one system and user prompt, with thinking mode off."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = _tokenizer(text, return_tensors="pt").to(_model.device)
    generated = _model.generate(
        **inputs,
        max_new_tokens=config.LLM_MAX_NEW_TOKENS,
        do_sample=config.LLM_DO_SAMPLE,
    )
    completion = generated[0][inputs["input_ids"].shape[-1]:]
    return _tokenizer.decode(completion, skip_special_tokens=True).strip()