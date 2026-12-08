import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class ByteTok:
    """Tiny byte-level tokenizer for tests (vocab 260, eos 257)."""
    eos_token_id = 257

    def encode(self, s, add_special_tokens=True):
        return ([256] if add_special_tokens else []) + list(s.encode())

    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=False):
        t = "".join(f"<{m['role']}>{m['content']}" for m in msgs) + ("<assistant>" if add_generation_prompt else "")
        return self.encode(t)


def tiny_llama(layers=2, dim=64, vocab=260):
    from mlx_lm.models import llama
    args = llama.ModelArgs(model_type="llama", hidden_size=dim, num_hidden_layers=layers,
                           intermediate_size=dim * 2, num_attention_heads=4, num_key_value_heads=2,
                           rms_norm_eps=1e-5, vocab_size=vocab, tie_word_embeddings=True)
    return llama.Model(args)


@pytest.fixture
def tok():
    return ByteTok()


@pytest.fixture
def data(tmp_path):
    p = tmp_path / "train.jsonl"
    rows = [{"text": f"luda says {i % 5}: the cat sat on the mat"} for i in range(64)]
    rows += [{"prompt": "Q: 2+2? A:", "completion": " 4"} for _ in range(16)]
    rows += [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}] * 8
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return str(p)
