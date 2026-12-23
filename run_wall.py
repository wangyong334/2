import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory


PROJECT = Path(__file__).resolve().parent
ARCHIVE = PROJECT.parent / "datasets" / "EV-IMO" / "train_wall_npz.tar.gz"


def main():
    parser = argparse.ArgumentParser(description="Run sOMS inference on EVIMO train/wall only")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--gpu", type=int, default=1, help="Physical GPU index in nvidia-smi")
    parser.add_argument("--cpu", action="store_true", help="Explicit CPU test instead of GPU")
    parser.add_argument("--full", action="store_true", help="All Wall training sequences and frames")
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error(f"Missing training archive: {args.archive}")
    if not args.cpu:
        uuid = subprocess.check_output(
            ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"],
            text=True,
        ).strip()
        if not uuid.startswith("GPU-") or len(uuid.splitlines()) != 1:
            parser.error(f"Cannot identify GPU {args.gpu}")
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        print(f"Physical GPU {args.gpu}: {uuid}", flush=True)

    import run_evimo

    if not args.cpu and not run_evimo.torch.cuda.is_available():
        parser.error("CUDA unavailable. Check the selected GPU and CUDA-enabled PyTorch installation.")
    output = PROJECT / "results" / ("train_wall" if args.full else "train_wall_check")
    output.mkdir(parents=True, exist_ok=True)
    print(f"Reading {args.archive}", flush=True)
    with TemporaryDirectory(dir=output) as folder, tarfile.open(args.archive, "r|gz") as archive:
        sequences = set()
        for member in archive:
            path = Path(member.name)
            if not member.isfile() or path.parent.as_posix() != "train/wall/npz" or path.suffix != ".npz":
                continue
            if path.name in sequences:
                parser.error(f"Duplicate sequence: {path.name}")
            sequences.add(path.name)
            print(f"Unpacking {member.name}", flush=True)
            with archive.extractfile(member) as source, (Path(folder) / path.name).open("xb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            if not args.full:
                break
        if not sequences:
            parser.error("No train/wall/npz/*.npz sequences in this archive")
        options = [folder, "--device", "cpu" if args.cpu else "cuda", "--out", str(output)]
        if not args.full:
            options.extend(["--limit", "10"])
        run_evimo.main(options)


if __name__ == "__main__":
    main()
