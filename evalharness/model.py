import numpy as np
from llama_cpp import Llama


class GGUFModel:
    def __init__(self, path, n_ctx=1024, n_threads=2, seed=0):
        self.name = path.split("/")[-1].replace(".gguf", "")
        self.llm = Llama(model_path=path, n_ctx=n_ctx, n_threads=n_threads,
                         logits_all=False, seed=seed, verbose=False)

    def next_token_logits(self, prompt):
        toks = self.llm.tokenize(prompt.encode(), add_bos=True)
        self.llm.reset()
        self.llm.eval(toks)
        n_vocab = self.llm.n_vocab()
        return np.ctypeslib.as_array(self.llm._ctx.get_logits(), shape=(n_vocab,)).astype(np.float64).copy()

    def letter_ids(self, letters):
        ids = []
        for L in letters:
            t = self.llm.tokenize((" " + L).encode(), add_bos=False)
            ids.append(t[-1])
        return ids

    def choose(self, prompt, letters):
        """Zero-shot multiple choice: argmax of next-token logit over ' A',' B',..."""
        lg = self.next_token_logits(prompt)
        ids = self.letter_ids(letters)
        sc = lg[ids]
        return int(np.argmax(sc)), sc

    def generate(self, user_prompt, max_tokens=160):
        out = self.llm.create_chat_completion(
            messages=[{"role": "user", "content": user_prompt}],
            max_tokens=max_tokens, temperature=0.0)
        return out["choices"][0]["message"]["content"]
