from llama_cpp import Llama
import sys
import os

#path
def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")

    return os.path.join(base_path, relative_path)

class CPUBackend:
    def __init__(self):
        self.llm = Llama(
            model_path= resource_path(r"C:\python_files\jupyter_notebook\assistant\models\qwen1_5b\qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"),
            n_ctx=4096,
            n_threads=4
        )

    def generate(self, prompt):
        output = self.llm(
            prompt,
            max_tokens=256,
            temperature=0.2
        )

        return output["choices"][0]["text"]