"""Proposer baseline: fine-tune FasterRCNN-MobileNetV3 on det tiles.

Train: tmp-train/det-data (ds0001-ds0004 tiles). Gate: ds0005 tiles —
per-class recall @IoU 0.5 plus mAP-ish summary. Smoke: --smoke runs
ds0001 tiles, 1 epoch, to validate the loop.
"""
import argparse, json, os
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


class Tiles(Dataset):
    def __init__(self, root, split, pages=None):
        coco = json.load(open(os.path.join(root, 'coco.json')))
        self.root = root
        self.imgs = [i for i in coco['images']
                     if i['split'] == split and (pages is None or i['page'] in pages)]
        anns = {}
        for a in coco['annotations']:
            anns.setdefault(a['image_id'], []).append(a)
        self.anns = anns

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, k):
        m = self.imgs[k]
        img = Image.open(os.path.join(self.root, 'tiles', m['file_name'])).convert('RGB')
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        boxes, labels = [], []
        for a in self.anns.get(m['id'], []):
            bx, by, bw, bh = a['bbox']
            boxes.append([bx, by, bx + bw, by + bh])
            labels.append(a['category_id'])
        t = {'boxes': torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
             'labels': torch.tensor(labels, dtype=torch.int64)}
        return x, t


def collate(b):
    return [x for x, _ in b], [t for _, t in b]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='tmp-train/det-data')
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--lr', type=float, default=0.0005)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--out', default='tmp-train/det-data/frcnn.pt')
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', dev, flush=True)
    pages = ['ds0001-1', 'ds0001-2', 'ds0001-3'] if args.smoke else None
    tr = Tiles(args.root, 'train', pages)
    print('train tiles:', len(tr), flush=True)

    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    net = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
    net.roi_heads.box_predictor = FastRCNNPredictor(net.roi_heads.box_predictor.cls_score.in_features, 8)
    # Symbols run tiny (dots ~5px, beams 200x8): dense small anchors, wide
    # aspects. RPN fg 0.5 + low-quality matches: stock 0.7 leaves most
    # symbol boxes with no positive anchor (background-only optimum).
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.models.detection.rpn import RPNHead
    from torchvision.models.detection._utils import Matcher
    levels = len(net.rpn.anchor_generator.sizes)
    net.rpn.anchor_generator = AnchorGenerator(
        sizes=((8, 16, 32, 64, 128, 256),) * levels,
        aspect_ratios=((0.25, 0.5, 1.0, 2.0, 4.0),) * levels)
    net.rpn.head = RPNHead(net.rpn.head.conv[0][0].in_channels, 6 * 5)
    net.rpn.proposal_matcher = Matcher(
        high_threshold=0.5, low_threshold=0.3, allow_low_quality_matches=True)
    net.to(dev)
    lr = args.lr if not args.smoke else 0.002
    # Fresh RPN/ROI heads need a hotter LR than the pretrained backbone.
    head_params = (list(net.rpn.parameters()) + list(net.roi_heads.parameters()))
    head_ids = {id(p) for p in head_params}
    base_params = [p for p in net.parameters() if id(p) not in head_ids]
    opt = torch.optim.SGD([{'params': base_params, 'lr': lr * 0.1},
                           {'params': head_params, 'lr': lr * 4.0}],
                          lr=lr, momentum=0.9, weight_decay=5e-4)
    loader = torch.utils.data.DataLoader(tr, batch_size=args.batch, shuffle=True,
                                         collate_fn=collate, num_workers=0)
    # Linear warmup (RPN objectness spikes on 1240px tiles) then step decay.
    iters_per_ep = max(1, len(loader))
    warmup = min(500, 2 * iters_per_ep)
    sched_w = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warmup)
    ep = 1 if args.smoke else args.epochs
    sched_s = torch.optim.lr_scheduler.StepLR(opt, step_size=max(4, ep - 8), gamma=0.1)
    it = 0
    for e in range(ep):
        net.train()
        tot, n = 0.0, 0
        comp = {}
        for x, t in loader:
            x = [i.to(dev) for i in x]
            t = [{k: v.to(dev) for k, v in d.items()} for d in t]
            losses = net(x, t)
            loss = sum(losses.values())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if it < warmup:
                sched_w.step()
            it += 1
            lv = loss.item()
            if not lv == lv:
                print(f'NaN at ep {e + 1} iter {it}', flush=True)
                return
            tot += lv
            n += 1
            for k, v in losses.items():
                comp[k] = comp.get(k, 0.0) + v.item()
        sched_s.step()
        detail = ' '.join(f'{k} {v / n:.3f}' for k, v in sorted(comp.items()))
        print(f'ep {e + 1}/{ep} loss {tot / max(1, n):.4f} [{detail}]', flush=True)
        if not tot == tot:  # NaN guard: stop before weights are poisoned
            print('NaN loss, aborting', flush=True)
            return
    torch.save(net.state_dict(), args.out if not args.smoke else args.out + '.smoke')
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    main()
