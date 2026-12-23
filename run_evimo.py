import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as functional

from functions.OMS_helpers import egomotion, initialize_oms


OMS_PARAMS = {
    "size_krn_center": 8, "sigma_center": 1,
    "size_krn_surround": 8, "sigma_surround": 4,
    "tau_memOMS": 0.02, "sc": 1, "ss": 1,
}


def event_frames(path, window_ms, limit):
    """Read trusted EVIMO v1 archives; metadata contains a pickled dictionary."""
    with np.load(path, allow_pickle=True) as archive:
        events = archive["events"]
        masks = archive["mask"] != 0
        frames = archive["meta"].item()["frames"]
    if len(frames) != len(masks) or events.ndim != 2 or events.shape[1] != 4:
        raise ValueError(f"{path}: expected matching frames/masks and N x 4 events")
    times = np.ascontiguousarray(events[:, 0])
    if np.any(times[1:] < times[:-1]):
        raise ValueError(f"{path}: event timestamps are not sorted")
    for index, frame in enumerate(frames[:limit]):
        end = float(frame["ts"])
        start_idx, end_idx = times.searchsorted([end - window_ms / 1000, end])
        coords = events[start_idx:end_idx, 1:3].astype(np.intp)
        active = np.zeros_like(masks[index])
        active[coords[:, 1], coords[:, 0]] = True
        yield active, active & masks[index]


def mean_or_none(values):
    return float(np.mean(values)) if values else None


@torch.no_grad()
def evaluate(path, args, preview_path):
    networks = initialize_oms("cpu", OMS_PARAMS)
    for network in networks:
        network.to(args.device).eval()
    ious, legacy_scores = [], []
    count = selected = 0
    preview = None
    for active, target in event_frames(path, args.window_ms, args.limit):
        count += 1
        oms, _ = egomotion(torch.from_numpy(active), *networks, args.device,
                           *active.shape, args.threshold)
        resized = functional.interpolate(oms[None], size=active.shape,
                                         mode="bilinear", align_corners=False)
        pred = resized[0, 0].bool().cpu().numpy() & active
        hits = np.count_nonzero(pred & target)
        union = np.count_nonzero(pred | target)
        if union:
            ious.append(hits / union)
        foreground = np.count_nonzero(target)
        if np.count_nonzero(active) - foreground < 2 * foreground:
            selected += 1
            predicted = np.count_nonzero(pred)
            if predicted:
                legacy_scores.append(hits / predicted)
        if preview is None or count == 10:
            preview = np.hstack([active, target, pred])
    if preview is None:
        raise ValueError(f"{path}: no annotated frames")
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(preview.astype(np.uint8) * 255).save(preview_path)
    return {
        "frames": count, "nonempty_unions": len(ious),
        "event_miou": mean_or_none(ious),
        "legacy_selected": selected, "legacy_nonempty_predictions": len(legacy_scores),
        "legacy_precision": mean_or_none(legacy_scores),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline sOMS on trusted EVIMO v1 NPZ data")
    parser.add_argument("data", type=Path, help="Official .npz sequence or evaluation folder")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threshold", type=float, default=0.86)
    parser.add_argument("--window-ms", type=float, default=20)
    parser.add_argument("--limit", type=int, help="Maximum annotated frames per sequence")
    parser.add_argument("--out", type=Path, default=Path("results/evimo"))
    args = parser.parse_args(argv)
    if not 0 <= args.threshold <= 1 or not 0 < args.window_ms < float("inf"):
        parser.error("threshold must be in [0, 1] and window-ms must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available; use --device cpu")
    if args.device == "cuda":
        print(f"Using {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})", flush=True)
    root = args.data.parent if args.data.is_file() else args.data
    paths = [args.data] if args.data.is_file() else sorted(root.rglob("*.npz"))
    if not paths or paths[0].suffix != ".npz":
        parser.error("no EVIMO .npz files found; extract the official evaluation archives first")
    torch.set_num_threads(1)
    report = {"settings": vars(args), "oms": OMS_PARAMS, "sequences": {}}
    for path in paths:
        relative = path.relative_to(root)
        print(f"Running {path}", flush=True)
        result = evaluate(path, args, args.out / relative.with_suffix(".png"))
        report["sequences"][relative.as_posix()] = result
        print(result, flush=True)
    output = args.out / "summary.json"
    output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
