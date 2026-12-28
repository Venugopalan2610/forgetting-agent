# A hash of the weights themselves, not of the saved file: the file's wrapper
# bytes can differ between machines even when every number is the same.
#
#   python tensor_hash.py runs/<name>/lora.pt

import hashlib
import sys

import torch

saved = torch.load(sys.argv[1], map_location="cpu")
h = hashlib.sha256()
for name in sorted(saved):
    t = saved[name].contiguous()
    h.update(name.encode())
    h.update(str(t.dtype).encode())
    h.update(str(tuple(t.shape)).encode())
    h.update(t.view(torch.uint8).numpy().tobytes() if t.dtype == torch.bfloat16 else t.numpy().tobytes())
print("tensor hash:", h.hexdigest())
