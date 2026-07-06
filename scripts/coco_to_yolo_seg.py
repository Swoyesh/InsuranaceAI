"""Convert CarDD COCO polygon annotations to YOLOv8-seg format.

For each split, writes one .txt per image with lines:
    class_id x1 y1 x2 y2 ... xn yn   (coords normalized to [0,1])

Class IDs are remapped to match Stage 1's CLASSES order so Stage 2 masks
can be fed straight into the Stage 1 classifier without a translation table.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.cardd_dataset import CLASSES, CLASS_TO_IDX


def build_cat_id_map(coco_categories):
    """CarDD COCO category_id -> Stage 1 class index (by name)."""
    m = {}
    for c in coco_categories:
        if c['name'] not in CLASS_TO_IDX:
            raise ValueError(f"unknown class in COCO: {c['name']!r}")
        m[c['id']] = CLASS_TO_IDX[c['name']]
    if len(m) != len(CLASSES):
        raise ValueError(f"expected {len(CLASSES)} classes, got {len(m)}")
    return m


def convert_split(coco_json_path, out_dir):
    with open(coco_json_path) as f:
        coco = json.load(f)

    cat_map = build_cat_id_map(coco['categories'])
    img_by_id = {im['id']: im for im in coco['images']}

    # group annotations by image_id
    ann_by_img = defaultdict(list)
    n_skipped_crowd = 0
    for a in coco['annotations']:
        if a.get('iscrowd', 0) == 1:
            n_skipped_crowd += 1
            continue
        ann_by_img[a['image_id']].append(a)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lines_written = 0
    class_counter = Counter()
    empty_images = 0

    for img_id, img_meta in img_by_id.items():
        w, h = img_meta['width'], img_meta['height']
        stem = Path(img_meta['file_name']).stem
        out_path = out_dir / f'{stem}.txt'

        lines = []
        for a in ann_by_img.get(img_id, []):
            cls = cat_map[a['category_id']]
            seg = a['segmentation']
            # COCO polygon segmentation is a list of polygons (list of flat [x,y,x,y,...])
            if not isinstance(seg, list):
                # RLE — CarDD shouldn't have these for iscrowd=0, but skip defensively
                continue
            for poly in seg:
                if len(poly) < 6:  # need >= 3 points
                    continue
                norm = []
                for i in range(0, len(poly), 2):
                    x = poly[i] / w
                    y = poly[i + 1] / h
                    norm.extend([f'{x:.6f}', f'{y:.6f}'])
                lines.append(f'{cls} ' + ' '.join(norm))
                class_counter[cls] += 1

        if not lines:
            empty_images += 1
        out_path.write_text('\n'.join(lines) + ('\n' if lines else ''))
        lines_written += len(lines)

    print(f'  images: {len(img_by_id)}  polygons written: {lines_written}  '
          f'empty labels: {empty_images}  skipped crowd: {n_skipped_crowd}')
    print(f'  per-class polygon counts: '
          + ', '.join(f'{CLASSES[i]}={class_counter[i]}' for i in range(len(CLASSES))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--coco-root', required=True,
                    help='CarDD_COCO dir containing annotations/instances_{train,val,test}2017.json')
    ap.add_argument('--out-root', required=True,
                    help='Output root; writes labels/{train,val,test}/*.txt')
    args = ap.parse_args()

    coco_root = Path(args.coco_root)
    out_root = Path(args.out_root)

    for split in ['train', 'val', 'test']:
        print(f'[{split}]')
        convert_split(
            coco_root / 'annotations' / f'instances_{split}2017.json',
            out_root / 'labels' / split,
        )


if __name__ == '__main__':
    main()
