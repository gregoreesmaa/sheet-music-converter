"""Threshold sweep for heatnet: per-class P/R/F1 @IoU 0.5 on heldout tiles."""
import json, os, sys
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_heat import HeatNet, CLASSES, STRIDE
from eval_heat import iou, detect

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='heatnet_pcwh_ft.pt')
    ap.add_argument('--split', default='heldout')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = HeatNet().to(dev)
    net.load_state_dict(torch.load(os.path.join(ROOT, a.weights), map_location=dev))
    coco = json.load(open(os.path.join(ROOT, 'coco.json')))
    imgs = [i for i in coco['images'] if i['split'] == a.split]
    anns = {}
    for an in coco['annotations']:
        anns.setdefault(an['image_id'], []).append(an)
    tiles = []
    for m in imgs:
        img = Image.open(os.path.join(ROOT, 'tiles', m['file_name'])).convert('L')
        x = torch.from_numpy(np.array(img)).float().unsqueeze(0).to(dev) / 255.0
        tiles.append((m, x))
    print(f'tiles: {len(tiles)} device: {dev}', flush=True)
    for thr in [0.5, 0.7, 0.8, 0.85, 0.9, 0.95]:
        tp = fp = fn = 0
        per = {c: [0, 0, 0] for c in CLASSES}
        ndet = 0
        for m, x in tiles:
            dets = detect(net, x, thr)
            ndet += len(dets)
            matched = set()
            for an in anns.get(m['id'], []):
                cls = CLASSES[an['category_id'] - 1]
                bx, by, bw, bh = an['bbox']
                gb = (bx, by, bx + bw, by + bh)
                hit = False
                for di, d in enumerate(dets):
                    if di in matched or d[1] != an['category_id']:
                        continue
                    if iou(gb, d[0]) >= 0.5:
                        matched.add(di)
                        hit = True
                        break
                if hit:
                    tp += 1
                    per[cls][0] += 1
                else:
                    fn += 1
                    per[cls][2] += 1
            for di in range(len(dets)):
                if di not in matched:
                    fp += 1
                    per[CLASSES[dets[di][1] - 1]][1] += 1
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f = 2 * p * r / max(1e-9, p + r)
        print(f'thr={thr}: P={p:.3f} R={r:.3f} F1={f:.3f} dets={ndet}', flush=True)
        for c in CLASSES:
            a_, b_, cc_ = per[c]
            pp = a_ / max(1, a_ + b_)
            rr = a_ / max(1, a_ + cc_)
            ff = 2 * pp * rr / max(1e-9, pp + rr)
            print(f'   {c:10s} P={pp:.3f} R={rr:.3f} F1={ff:.3f}', flush=True)


if __name__ == '__main__':
    main()
