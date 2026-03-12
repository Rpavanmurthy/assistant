from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

class GPUBackend:
    def __init__(self):
        model_id = "Qwen/Qwen2.5-Coder-7B-Instruct"

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            load_in_4bit=True,
            torch_dtype=torch.float16
        )

    def generate(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")

        output = self.model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.2
        )

        return self.tokenizer.decode(output[0], skip_special_tokens=True)