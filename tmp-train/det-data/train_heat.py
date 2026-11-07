"""Heatmap proposer v1: CenterNet-style center heat + wh regression.

Fully convolutional (ONNX-friendly, no NMS): input [N,1,1240,1240]
grayscale tile, outputs heat [N,7,310,310] (stride 4) and wh [N,2,310,310].
Peaks + wh form boxes; gated per-class @IoU 0.5 on ds0005 tiles.
"""
import argparse, json, os
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ['Note', 'Rest', 'Beam', 'Hook', 'Accidental', 'NoteDot', 'Clef']
CLS = {c: i for i, c in enumerate(CLASSES)}
STRIDE = 2


def gaussian(h, w, cy, cx, radius):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * radius ** 2))


class TileSet(torch.utils.data.Dataset):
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
        img = Image.open(os.path.join(self.root, 'tiles', m['file_name'])).convert('L')
        H = W = img.size[0]
        gh, gw = H // STRIDE, W // STRIDE
        heat = np.zeros((len(CLASSES), gh, gw), dtype=np.float32)
        wh = np.zeros((2 * len(CLASSES), gh, gw), dtype=np.float32)
        reg_mask = np.zeros((len(CLASSES), gh, gw), dtype=np.float32)
        for a in self.anns.get(m['id'], []):
            c = a['category_id'] - 1
            bx, by, bw, bh = a['bbox']
            cx, cy = (bx + bw / 2) / STRIDE, (by + bh / 2) / STRIDE
            r = max(1.0, min(bw, bh) / STRIDE / 3.0)
            g = gaussian(gh, gw, cy, cx, r)
            heat[c] = np.maximum(heat[c], g)
            sel = g > 0.2
            wh[2 * c][sel] = bw / W
            wh[2 * c + 1][sel] = bh / H
            reg_mask[c][sel] = 1.0
        x = torch.from_numpy(np.array(img)).float().unsqueeze(0) / 255.0
        return x, torch.from_numpy(heat), torch.from_numpy(wh), torch.from_numpy(reg_mask)


class HeatNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Sequential(nn.Conv2d(1, 32, 7, stride=2, padding=3),
                                nn.BatchNorm2d(32), nn.ReLU())
        self.c2 = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1),
                                nn.BatchNorm2d(64), nn.ReLU())
        self.c3 = nn.Sequential(nn.Conv2d(64, 128, 3, stride=2, padding=1),
                                nn.BatchNorm2d(128), nn.ReLU())
        self.up = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU())
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU())
        self.heat = nn.Conv2d(32, len(CLASSES), 3, padding=1)
        self.wh = nn.Conv2d(32, 2 * len(CLASSES), 3, padding=1)

    def forward(self, x):
        f = self.up2(self.up(self.c3(self.c2(self.c1(x)))))
        return self.heat(f), self.wh(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='tmp-train/det-data')
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--out', default='tmp-train/det-data/heatnet.pt')
    ap.add_argument('--init', default=None)
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', dev, flush=True)
    pages = ['ds0001-1', 'ds0001-2', 'ds0001-3'] if args.smoke else None
    tr = TileSet(args.root, 'train', pages)
    print('tiles:', len(tr), flush=True)
    loader = torch.utils.data.DataLoader(tr, batch_size=args.batch, shuffle=True,
                                         num_workers=0)
    net = HeatNet().to(dev)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev))
        print('init from', args.init, flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    ep = 1 if args.smoke else args.epochs
    for e in range(ep):
        net.train()
        tot, n = 0.0, 0
        for x, heat, wh, mask in loader:
            x, heat, wh, mask = x.to(dev), heat.to(dev), wh.to(dev), mask.to(dev)
            h, w = net(x)
            # Balanced BCE: per-class pos/neg means (posw=1). Gradient mass
            # is balanced by construction while the optimum stays p*=y, so
            # peaks stay at centers for rare and abundant classes alike.
            bce = F.binary_cross_entropy_with_logits(h, heat, reduction='none')
            posm = (heat > 0.5).float()
            negm = 1 - posm
            lp = (bce * posm).sum(dim=(0, 2, 3)) / posm.sum(dim=(0, 2, 3)).clamp_min(1.0)
            ln = (bce * negm).sum(dim=(0, 2, 3)) / negm.sum(dim=(0, 2, 3)).clamp_min(1.0)
            loss_h = (lp + ln).mean()
            w2 = w.view(-1, len(CLASSES), 2, w.size(2), w.size(3))
            wh2 = wh.view(-1, len(CLASSES), 2, wh.size(2), wh.size(3))
            lw = ((w2 - wh2).abs() * mask.unsqueeze(2)).sum(dim=(0, 3, 4)) / \
                mask.sum(dim=(0, 2, 3)).clamp_min(1.0).unsqueeze(1)
            loss_w = lw.mean()
            loss = loss_h + 0.5 * loss_w
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            n += len(x)
        print(f'ep {e + 1}/{ep} loss {tot / max(1, n):.4f}', flush=True)
    torch.save(net.state_dict(), args.out)
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    main()
