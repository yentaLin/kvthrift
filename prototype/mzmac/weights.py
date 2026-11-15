"""Weight-layer unload / reload.  Port of mzcache_weight.{h,cpp} and mzcache_weight_ops.cpp.

mzCache dumps every transformer layer to its own file on the first run and reloads layers
with O_DIRECT.  MLX checkpoints are safetensors, where every tensor already has a fixed
byte range, so no dump is needed: a layer is reloaded by reading its ranges straight from
the checkpoint.  Unloading therefore writes nothing to the SSD.

As in mzCache, layers are unloaded from the rear (cur_layer_idx_to_unload counts down) and
reloaded front-first by READ workers, and a layer's reload is one of the jobs its
LayerSync waits for.  Workers read into numpy; the main thread turns that into mx.arrays.

KVThrift's first prototype keeps weights out of the eviction set (midterm section 3.1),
so the engine enables this only with manage_weights=True.
"""

import glob
import json
import os
import struct

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from .kv_state import _open, pread_full

_DTYPES = {"F16": np.float16, "F32": np.float32, "U32": np.uint32, "I32": np.int32,
           "U8": np.uint8, "I8": np.int8, "U16": np.uint16, "I64": np.int64, "BF16": np.uint16}


class WeightManager:
    def __init__(self, model, model_path: str, layer_prefix: str = "model.layers.", nocache: bool = True):
        self.layers = model.model.layers
        self.n_layers = len(self.layers)
        self.nocache = nocache
        self.unloaded = [False] * self.n_layers
        self.host = [None] * self.n_layers
        self.cur_layer_idx_to_unload = self.n_layers - 1
        # layer -> [(param path inside the layer, file, offset, nbytes, safetensors dtype, shape)]
        self.index = [[] for _ in range(self.n_layers)]
        for path in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(hlen))
            base = 8 + hlen
            for name, meta in header.items():
                if not name.startswith(layer_prefix):
                    continue
                idx, rel = name[len(layer_prefix):].split(".", 1)
                b, e = meta["data_offsets"]
                self.index[int(idx)].append((rel, path, base + b, e - b, meta["dtype"], meta["shape"]))
        have = {k for k, _ in tree_flatten(self.layers[0].parameters())}
        self.supported = bool(self.index[0]) and {r[0] for r in self.index[0]} == have
        self.layer_bytes = [sum(r[3] for r in rows) for rows in self.index]

    @property
    def n_cur_unload_layers(self) -> int:
        return sum(self.unloaded)

    def unload_layers(self, n: int = 1) -> int:
        """Unload n more layers from the rear.  mzCache: mzcache_unload_layers.  Returns bytes freed."""
        freed = 0
        while n > 0 and self.cur_layer_idx_to_unload >= 0 and self.supported:
            i = self.cur_layer_idx_to_unload
            stub = [(rel, mx.zeros((1,), dtype=mx.float16)) for rel, *_ in self.index[i]]
            self.layers[i].update(tree_unflatten(stub))
            self.unloaded[i] = True
            freed += self.layer_bytes[i]
            self.cur_layer_idx_to_unload -= 1
            n -= 1
        return freed

    def read_job(self, layer: int):
        """Worker thread: checkpoint byte ranges -> host arrays.  mzCache: read_weight_layer."""
        out, fds = [], {}
        try:
            for rel, path, off, nbytes, dtype, shape in self.index[layer]:
                if path not in fds:
                    fds[path] = _open(path, False, self.nocache)
                buf = pread_full(fds[path], nbytes, off)
                out.append((rel, buf.view(_DTYPES[dtype]).reshape(shape), dtype))
        finally:
            for fd in fds.values():
                os.close(fd)
        self.host[layer] = out

    def materialize(self, layer: int):
        """Main thread: host arrays -> layer parameters."""
        if self.host[layer] is None:
            return
        params = []
        for rel, a, dtype in self.host[layer]:
            arr = mx.array(a)
            params.append((rel, arr.view(mx.bfloat16) if dtype == "BF16" else arr))
        self.layers[layer].update(tree_unflatten(params))
        mx.eval(self.layers[layer].parameters())
        self.host[layer] = None
        self.unloaded[layer] = False
        if not any(self.unloaded):
            self.cur_layer_idx_to_unload = self.n_layers - 1
