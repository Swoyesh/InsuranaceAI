"""Create data/cardd_yolo/images/{train,val,test} pointing at CarDD image dirs.

Uses directory junctions on Windows (no admin needed) and symlinks elsewhere.
Falls back to copy if both fail.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
COCO_ROOT = REPO_ROOT / 'data' / 'cardd' / 'CarDD_release' / 'CarDD_COCO'
YOLO_ROOT = REPO_ROOT / 'data' / 'cardd_yolo'

SPLITS = {
    'train': COCO_ROOT / 'train2017',
    'val': COCO_ROOT / 'val2017',
    'test': COCO_ROOT / 'test2017',
}


def make_link(src: Path, dst: Path) -> str:
    """Return 'junction' | 'symlink' | 'copy' describing what was done."""
    src = src.resolve()
    if dst.exists() or dst.is_symlink():
        # already pointing at something — remove and redo
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)

    dst.parent.mkdir(parents=True, exist_ok=True)

    if os.name == 'nt':
        # Windows directory junction — no admin required
        r = subprocess.run(
            ['cmd', '/c', 'mklink', '/J', str(dst), str(src)],
            capture_output=True, text=True,
        )
        if r.returncode == 0:
            return 'junction'
        print(f'  mklink /J failed: {r.stderr.strip()}', file=sys.stderr)

    try:
        os.symlink(src, dst, target_is_directory=True)
        return 'symlink'
    except (OSError, NotImplementedError) as e:
        print(f'  symlink failed: {e}. Falling back to copy (this will duplicate ~5.6 GB).',
              file=sys.stderr)
        shutil.copytree(src, dst)
        return 'copy'


def main():
    for split, src in SPLITS.items():
        if not src.exists():
            print(f'[{split}] SOURCE MISSING: {src}', file=sys.stderr)
            sys.exit(1)
        dst = YOLO_ROOT / 'images' / split
        kind = make_link(src, dst)
        n = len(list(src.glob('*.jpg')))
        print(f'[{split}] {kind}: {dst} -> {src}  ({n} images)')


if __name__ == '__main__':
    main()
