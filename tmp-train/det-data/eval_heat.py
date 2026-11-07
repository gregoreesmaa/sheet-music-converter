import json, os
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from train_heat import HeatNet, CLASSES, STRIDE

ROOT = 'tmp-train/det-data'


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = ix1 - ix0, iy1 - iy0
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def detect(net, x, thr=0.5):
    net.eval()
    with torch.no_grad():
        h, w = net(x.unsqueeze(0))
        p = torch.sigmoid(h)[0]
        keep = (F.max_pool2d(p.unsqueeze(0), 3, stride=1, padding=1)[0] == p) & (p >= thr)
        out = []
        for c in range(p.size(0)):
            for yy, xx in keep[c].nonzero().tolist():
                bw = w[0, 2 * c, yy, xx].item() * 1240
                bh = w[0, 2 * c + 1, yy, xx].item() * 1240
                cx, cy = (xx + 0.5) * STRIDE, (yy + 0.5) * STRIDE
                out.append(((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), c + 1,
                            p[c, yy, xx].item()))
        return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='heldout')
    ap.add_argument('--thr', type=float, default=0.5)
    ap.add_argument('--weights', default='heatnet.pt')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = HeatNet().to(dev)
    net.load_state_dict(torch.load(os.path.join(ROOT, a.weights), map_location=dev))

    coco = json.load(open(os.path.join(ROOT, 'coco.json')))
    imgs = [i for i in coco['images'] if i['split'] == a.split]
    anns = {}
    for an in coco['annotations']:
        anns.setdefault(an['image_id'], []).append(an)
    hits = {c: 0 for c in CLASSES}
    tot = {c: 0 for c in CLASSES}
    ndet = 0
    for m in imgs:
        img = Image.open(os.path.join(ROOT, 'tiles', m['file_name'])).convert('L')
        x = torch.from_numpy(np.array(img)).float().unsqueeze(0).to(dev) / 255.0
        dets = detect(net, x, a.thr)
        ndet += len(dets)
        for an in anns.get(m['id'], []):
            cls = CLASSES[an['category_id'] - 1]
            tot[cls] += 1
            bx, by, bw, bh = an['bbox']
            gb = (bx, by, bx + bw, by + bh)
            if any(d[1] == an['category_id'] and iou(gb, d[0]) >= 0.5 for d in dets):
                hits[cls] += 1
    for c in CLASSES:
        print(f'{c:10s} {hits[c]:4d}/{tot[c]:4d} = {hits[c] / max(1, tot[c]):.3f}')
    print(f'detections @{a.thr}: {ndet} over {len(imgs)} tiles')


if __name__ == '__main__':
    main()
