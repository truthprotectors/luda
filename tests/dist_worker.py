"""Run under `mlx.launch -n 2 --backend ring`: checks collectives + DP training agree across ranks."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).parent))
import mlx.core as mx
from mlx.utils import tree_flatten
from luda import dist
from luda.train import TrainConfig, train
from conftest import tiny_llama, ByteTok

g = dist.init("ring", strict=True)
r, n = g.rank(), g.size()
s = dist.all_reduce(mx.array([float(r + 1)])).item()
assert s == n * (n + 1) / 2, s
grads = {"w": mx.full((1000,), float(r)), "b": mx.full((7,), float(r))}
avg = dist.average_gradients(grads, bucket_bytes=1024)
assert mx.allclose(avg["w"], mx.full((1000,), (n - 1) / 2)), avg["w"][:3]
b = dist.broadcast_tree({"x": mx.full((3,), float(r + 5))})
assert mx.allclose(b["x"], mx.full((3,), 5.0))

out = sys.argv[1]
rows = [{"text": f"row {i} luda trains on many macs"} for i in range(64)]
Path(out).mkdir(parents=True, exist_ok=True)
(Path(out) / "d.jsonl").write_text("\n".join(json.dumps(x) for x in rows))
mx.random.seed(0)
m = tiny_llama()
cfg = TrainConfig(data=str(Path(out) / "d.jsonl"), out=str(Path(out) / "ad"), steps=20, batch_size=4,
                  lr=3e-3, warmup=2, lora_layers=2, lora_rank=4, log_every=5, max_len=48, seed=0)
res = train(cfg, model=m, tokenizer=ByteTok(), log=lambda *a: None)
# every rank must hold identical LoRA weights: gather each rank's full vector over the network
flat = mx.concatenate([v.reshape(-1) for _, v in tree_flatten(m.trainable_parameters())])
allw = dist.all_gather(flat[None])          # (world, P)
mx.eval(allw)
same = all(mx.allclose(allw[0], allw[i], atol=1e-6).item() for i in range(1, n))
if r == 0:
    assert same, "ranks diverged"
    print("DIST_OK", n, res["history"][-1], flush=True)
