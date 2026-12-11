import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from .model import count_params


@torch.no_grad()
def profile(model, size=256, device="cpu", runs=20):
    """Params and torch-counted GFLOPs (= 2*MACs), mean latency, batch 1.

    Do NOT use this output to assert equivalence with the paper's Keras profiler.
    """
    model = model.to(device).eval()
    x = torch.randn(1, 3, size, size, device=device)
    with FlopCounterMode(display=False) as fc:
        model(x)
    flops = fc.get_total_flops()
    for _ in range(3):
        model(x)
    if device != "cpu" and str(device).startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(device).startswith("mps"):
        torch.mps.synchronize()
    ms = (time.perf_counter() - t0) / runs * 1000
    return dict(params_M=count_params(model) / 1e6, GFLOPs=flops / 1e9, GMACs=flops / 2e9,
                latency_ms=ms, device=str(device))
