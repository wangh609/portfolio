"""Portable CLI for the accepted RGB-D perception frontend (no robot control)."""
from pathlib import Path
import argparse
import json
import math
import os

ROOT = Path(__file__).resolve().parent


def prepare_config(path, device, reference=False):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    for section, key in [('gat', 'weights'), ('association_v3', 'checkpoint'),
                         ('dynamic_head_v3', 'checkpoint')]:
        value = Path(config[section][key])
        config[section][key] = str(value if value.is_absolute() else ROOT/value)
    config['association_v3']['device'] = device
    config['dynamic_head_v3']['device'] = device
    config['dynamic_head_v3']['execution_mode'] = (
        'reference' if device == 'cpu' or reference else 'pinned_async')
    config['experiment_mode'] = 'accepted_baseline_b_' + config['dynamic_head_v3']['execution_mode']
    return config


def run(manifest, config, output, device='cpu', reference=False):
    import torch
    from cadg_phase1.pipeline import CadgPythonPipeline
    from cadg_phase1.optimizations import accepted_frontend
    from cadg_phase1.io import FrameManifest
    output = Path(output).resolve()
    manifest = Path(manifest).resolve()
    records = FrameManifest(manifest).records
    ids = [r.frame_id for r in records]
    times = [r.timestamp for r in records]
    if any(i < 0 for i in ids) or ids != sorted(set(ids)):
        raise ValueError('Frame IDs must be nonnegative, unique and increasing')
    if not all(math.isfinite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('Timestamps must be finite and strictly increasing')
    if output.exists() and any(output.iterdir()):
        raise RuntimeError('Nonempty output preserved; choose a new directory: '+str(output))
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --device cpu for a functional smoke test')
    torch.set_num_threads(1)
    import cv2
    cv2.setNumThreads(1)
    resolved = prepare_config(config, device, reference)
    output.mkdir(parents=True, exist_ok=True)
    config_path = output/'resolved_config.json'
    config_path.write_text(json.dumps(resolved, indent=2)+'\n', encoding='utf-8')
    pipeline = CadgPythonPipeline(config_path, output)
    # --reference changes only the CUDA executor, not the accepted geometry.
    with accepted_frontend(pipeline):
        report = pipeline.run(manifest)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/tabletop.json')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--reference', action='store_true', help='Use reference CUDA executor instead of pinned_async')
    args=parser.parse_args()
    run(args.manifest,args.config,args.output,args.device,args.reference)


if __name__=='__main__':
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'
    main()
