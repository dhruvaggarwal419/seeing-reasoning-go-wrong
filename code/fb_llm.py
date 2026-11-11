"""vLLM wrapper: chat-formatted generation with an optional assistant prefix and optional LoRA adapter."""
import os
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


class Runner:
    def __init__(self, model, lora=False, max_model_len=4096, gpu_mem=None):
        self.model = model
        gm = float(gpu_mem or os.environ.get("FB_GPU_MEM", "0.80"))
        kw = dict(model=model, dtype="bfloat16", max_model_len=max_model_len, gpu_memory_utilization=gm,
                  seed=0, enforce_eager=os.environ.get("FB_EAGER", "0") == "1", trust_remote_code=True)
        if os.environ.get("FB_QUANT") == "bnb":
            kw.update(quantization="bitsandbytes")
        if lora:
            kw.update(enable_lora=True, max_lora_rank=32, max_loras=1)
        self.llm = LLM(**kw)
        self.tok = self.llm.get_tokenizer()
        self._lora_id = 0

    def chat(self, prompt, prefix=""):
        msgs = [{"role": "user", "content": prompt}]
        try:
            t = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            t = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return t + prefix

    def lora_req(self, path):
        if not path:
            return None
        self._lora_id += 1
        return LoRARequest(f"a{self._lora_id}", self._lora_id, path)

    def generate(self, items, max_tokens, temperature=0.0, n=1, lora=None, seed=0):
        """items: list of (prompt, assistant_prefix).  Returns list (per item) of n strings."""
        if not items:
            return []
        sp = SamplingParams(n=n, temperature=temperature, top_p=1.0 if temperature == 0 else 0.95,
                            max_tokens=max_tokens, seed=seed)
        texts = [self.chat(p, pre) for p, pre in items]
        outs = self.llm.generate(texts, sp, lora_request=lora, use_tqdm=False)
        return [[c.text for c in o.outputs] for o in outs]
