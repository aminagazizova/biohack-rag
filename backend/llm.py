from functools import cached_property, lru_cache


class LocalModel:
    def __init__(self, name: str):
        self.name = name

    @cached_property
    def loaded(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        compact_cpu = self.name in {"Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"}
        dtype = torch.float16 if device in {"cuda", "mps"} else torch.bfloat16 if compact_cpu else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(self.name)
        model = AutoModelForCausalLM.from_pretrained(self.name, torch_dtype=dtype).to(device)
        model.eval()
        return tokenizer, model

    def generate(self, system: str, user: str, max_new_tokens=256) -> str:
        import torch
        tokenizer, model = self.loaded
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        if inputs.input_ids.shape[1] > 6000:
            raise ValueError("Контекст превышает допустимый размер")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


@lru_cache(maxsize=2)
def get_model(name: str) -> LocalModel:
    if name == "auto":
        import torch
        name = "Qwen/Qwen2.5-3B-Instruct" if torch.cuda.is_available() else "Qwen/Qwen2.5-1.5B-Instruct"
    return LocalModel(name)
