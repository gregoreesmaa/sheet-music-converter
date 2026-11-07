"""Proposer gate: FasterRCNN on ds0005 tiles, per-class recall @IoU 0.5."""
import json, os
import numpy as np
from PIL import Image

import torch
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.rpn import RPNHead

CLASSES = ['Note', 'Rest', 'Beam', 'Hook', 'Accidental', 'NoteDot', 'Clef']
ROOT = 'tmp-train/det-data'
THR = 0.5


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = ix1 - ix0, iy1 - iy0
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='heldout')
    ap.add_argument('--thr', type=float, default=0.5)
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    global THR
    THR = a.thr
    split = a.split
    net = fasterrcnn_mobilenet_v3_large_fpn(weights=None)
    net.roi_heads.box_predictor = FastRCNNPredictor(
        net.roi_heads.box_predictor.cls_score.in_features, 8)
    levels = len(net.rpn.anchor_generator.sizes)
    net.rpn.anchor_generator = AnchorGenerator(
        sizes=((8, 16, 32, 64, 128, 256),) * levels,
        aspect_ratios=((0.25, 0.5, 1.0, 2.0, 4.0),) * levels)
    net.rpn.head = RPNHead(net.rpn.head.conv[0][0].in_channels, 6 * 5)
    net.load_state_dict(torch.load(os.path.join(ROOT, 'frcnn.pt'), map_location=dev))
    net.to(dev).eval()

    coco = json.load(open(os.path.join(ROOT, 'coco.json')))
    imgs = [i for i in coco['images'] if i['split'] == split]
    anns = {}
    for a in coco['annotations']:
        anns.setdefault(a['image_id'], []).append(a)
    hits = {c: 0 for c in CLASSES}
    tot = {c: 0 for c in CLASSES}
    ndet = 0
    with torch.no_grad():
        for m in imgs:
            img = Image.open(os.path.join(ROOT, 'tiles', m['file_name'])).convert('RGB')
            x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().to(dev) / 255.0
            out = net([x])[0]
            keep = out['scores'] >= THR
            dets = [(out['boxes'][k].tolist(), int(out['labels'][k])) for k in keep.nonzero()[:, 0]]
            ndet += len(dets)
            for a in anns.get(m['id'], []):
                cls = CLASSES[a['category_id'] - 1]
                tot[cls] += 1
                bx, by, bw, bh = a['bbox']
                gb = (bx, by, bx + bw, by + bh)
                if any(d[1] == a['category_id'] and iou(gb, d[0]) >= 0.5 for d in dets):
                    hits[cls] += 1
    for c in CLASSES:
        print(f'{c:10s} {hits[c]:4d}/{tot[c]:4d} = {hits[c] / max(1, tot[c]):.3f}')
    print(f'detections @0.5: {ndet} over {len(imgs)} tiles')


if __name__ == '__main__':
    main()
