#!/usr/bin/env python3
"""Reproducible inference-only RAFM-TransLite timing + device metadata.

This is a NEW benchmark and does not certify any previously reported timing.
No training, checkpoints or datasets are required. When no checkpoint is supplied,
randomly initialized weights are used for model architecture timing only.

Example on the author's workstation:
  python scripts/benchmark_latency_provenance.py --device both --warmup 30 \
    --repeats 100 --batch-size 1 --size 256 --out benchmark_provenance.json
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from rafm.model import build_model, count_params, VARIANTS


def cpu_model_name():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.lower().startswith('model name') and ':' in line:
                return line.split(':', 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or 'not reported by host OS'


def quantile95(values):
    vals = sorted(values)
    if not vals:
        return None
    idx = (len(vals) - 1) * 0.95
    lo = int(idx)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (idx - lo)


def checkpoint_state(checkpoint, dev):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if isinstance(state, dict):
        for key in ('model', 'state_dict', 'model_state_dict'):
            if isinstance(state.get(key), dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise ValueError('Checkpoint does not hold a state_dict mapping')
    # Support DistributedDataParallel prefixes without changing tensors.
    state = {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}
    return state


def run_one(args, device):
    torch.manual_seed(0)
    model = build_model(args.variant)
    info = {'device_argument': str(device), 'model_parameters': count_params(model),
            'variant': args.variant, 'model_config': model.config,
            'batch_size': args.batch_size, 'input_size': [args.size, args.size],
            'dtype': 'float32', 'warmup_forward_passes': args.warmup,
            'timed_forward_passes': args.repeats,
            'method': 'eval(); torch.inference_mode(); per-forward perf_counter timing; '\
                      'CUDA synchronize before/after each timed forward; no autocast; no torch.compile'}
    if args.checkpoint:
        # Inference latency is normally independent of learned weight values.
        model.load_state_dict(checkpoint_state(args.checkpoint, device), strict=True)
        info['checkpoint'] = str(Path(args.checkpoint).name)
    else:
        info['checkpoint'] = None
        info['weight_status'] = 'random initialization; runtime profiling only, not accuracy reproduction'
    if device.type == 'cuda':
        props = torch.cuda.get_device_properties(device)
        info['hardware'] = {'gpu': props.name, 'total_vram_gib': round(props.total_memory / 2**30, 3),
                            'cuda_runtime': torch.version.cuda, 'cudnn_version': torch.backends.cudnn.version(),
                            'compute_capability': f'{props.major}.{props.minor}'}
    else:
        info['hardware'] = {'cpu_model': cpu_model_name(), 'cpu_logical_cores': os.cpu_count(),
                            'torch_cpu_threads': torch.get_num_threads()}
    model = model.to(device).eval()
    inputs = torch.randn(args.batch_size, 3, args.size, args.size, device=device, dtype=torch.float32)

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    # Two operations per MAC (PyTorch flop-counter convention); count the
    # actual instantiated architecture, not a hard-coded paper number.
    from torch.utils.flop_counter import FlopCounterMode
    with torch.inference_mode(), FlopCounterMode(display=False) as fc:
        model(inputs)
    ops = fc.get_total_flops()
    info['GFLOPs'] = ops / 1e9 / args.batch_size
    info['GMACs'] = ops / 2e9 / args.batch_size
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(inputs)
        sync()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(args.repeats):
            sync()
            start = time.perf_counter_ns()
            model(inputs)
            sync()
            times.append((time.perf_counter_ns() - start) / 1e6)
    info['latency_ms_per_batch'] = {
        'mean': statistics.mean(times),
        'median': statistics.median(times),
        'sample_std': statistics.stdev(times) if len(times) > 1 else 0.0,
        'p95': quantile95(times),
        'min': min(times), 'max': max(times),
    }
    info['latency_ms_per_image_mean'] = info['latency_ms_per_batch']['mean'] / args.batch_size
    if device.type == 'cuda':
        info['cuda_peak_memory'] = {
            'max_memory_allocated_mib': round(torch.cuda.max_memory_allocated(device) / 2**20, 3),
            'max_memory_reserved_mib': round(torch.cuda.max_memory_reserved(device) / 2**20, 3),
            'definition': 'CUDA allocator peaks during timed forward passes; includes resident model and input allocations'
        }
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--variant', choices=sorted(VARIANTS), default='rafm_translite')
    p.add_argument('--device', choices=['cpu', 'cuda', 'both'], default='both')
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--warmup', type=int, default=30)
    p.add_argument('--repeats', type=int, default=100)
    p.add_argument('--cpu-threads', type=int, default=0, help='0 = existing PyTorch default')
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--out', default='benchmark_provenance.json')
    args = p.parse_args()
    if args.batch_size < 1 or args.repeats < 2 or args.warmup < 0 or args.size <= 0 or args.size % 16:
        p.error('batch-size >= 1, repeats >= 2, warmup >= 0 and size a positive multiple of 16 are required')
    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    if args.device in ('cuda', 'both') and not torch.cuda.is_available():
        if args.device == 'cuda':
            p.error('CUDA is unavailable; run the --device cpu mode or use a CUDA workstation')
        print('CUDA unavailable: recording CPU-only results', file=sys.stderr)
    devices = [torch.device('cpu')]
    if args.device == 'cuda':
        devices = [torch.device('cuda:0')]
    elif args.device == 'both' and torch.cuda.is_available():
        devices.append(torch.device('cuda:0'))
    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'python_version': sys.version.split()[0],
        'pytorch_version': torch.__version__,
        'operating_system': platform.platform(),
        'source_code': 'RAFM-TransLite PyTorch reference (paper-aligned v0.2)',
        'note': 'New reproducible inference-only architecture benchmark; not verification of historical 3.80/22.80 ms timings.',
        'results': [run_one(args, d) for d in devices]
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=list) + '\n', encoding='utf8')
    print(json.dumps({'output': str(out.resolve()),
                      'results': [{k: v for k, v in r.items() if k in ('device_argument', 'latency_ms_per_image_mean', 'cuda_peak_memory')} for r in result['results']]}, indent=2))


if __name__ == '__main__':
    main()
