import mlx.core as mx
import mlx.nn as nn

from luda.train import chunked_ce_sum


class Toy(nn.Module):
    def __init__(self, vocab=97, dim=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, dim)
        self.lm = nn.Linear(dim, vocab, bias=False)

    def hidden(self, x):
        return mx.tanh(self.proj(self.emb(x)))

    def head(self, h):
        return mx.tanh(self.lm(h) * 0.5 / 20) * 20        # Muse-style scale + soft-cap


def _full(m, x, y, mask):
    logits = m.head(m.hidden(x)).astype(mx.float32)
    return (nn.losses.cross_entropy(logits, y) * mask).sum()


def test_chunked_matches_full_loss_and_grads():
    mx.random.seed(0)
    m = Toy()
    m.lm.freeze()                       # chunked CE is for a frozen head (LoRA on the layers)
    x = mx.random.randint(0, 97, (2, 37))
    y = mx.random.randint(0, 97, (2, 37))
    mask = (mx.random.uniform(shape=(2, 37)) > 0.3).astype(mx.float32)
    f_full = lambda p: (m.update(p), _full(m, x, y, mask))[1]
    f_chunk = lambda p: (m.update(p), chunked_ce_sum(m.head, m.hidden(x), y, mask, chunk=8))[1]
    lf, gf = mx.value_and_grad(f_full)(m.trainable_parameters())
    lc, gc = mx.value_and_grad(f_chunk)(m.trainable_parameters())
    assert abs(lf.item() - lc.item()) < 1e-3 * abs(lf.item())
    from mlx.utils import tree_flatten
    for (k, a), (_, b) in zip(tree_flatten(gf), tree_flatten(gc)):
        assert mx.allclose(a, b, atol=1e-4, rtol=1e-3).item(), k


def test_short_sequence_takes_single_chunk():
    m = Toy()
    x = mx.zeros((1, 5), dtype=mx.int32)
    y = mx.ones((1, 5), dtype=mx.int32)
    mask = mx.ones((1, 5))
    assert abs(chunked_ce_sum(m.head, m.hidden(x), y, mask, chunk=512).item() - _full(m, x, y, mask).item()) < 1e-4


def test_trainable_head_uses_full_path():
    from luda.train import _frozen_head
    m = Toy(); m.lm_head = m.lm
    assert not _frozen_head(m)
    m.lm_head.freeze()
    assert _frozen_head(m)
