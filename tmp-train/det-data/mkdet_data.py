"""Detection dataset: symbox pages -> overlapping tiles + COCO boxes.

Covers ds0001-ds0005 (30 pages). Classes kept for the proposer (10,
ids 1-10 in order, 0 = background): NoteBlack, Rest, Beam, Hook,
Accidental, NoteDot, Clef, NoteVoid, Stem, Flag; everything else is
background. A GT box joins a tile when its center falls inside; boxes
are clipped to the tile. Split: ds0005 held out (SER pages).
"""
import argparse, json, os, glob
from PIL import Image

CLASSES = ['NoteBlack', 'Rest', 'Beam', 'Hook', 'Accidental', 'NoteDot', 'Clef',
           'NoteVoid', 'Stem', 'Flag']
CLS = {c: i + 1 for i, c in enumerate(CLASSES)}  # 0 = background


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--render-dir', default='data-gen/score-corpus/big500-renders')
    ap.add_argument('--symbox-dir', default='data-gen/score-corpus/big500-symbox')
    ap.add_argument('--scores', nargs='+', default=['ds0001', 'ds0002', 'ds0003', 'ds0004', 'ds0005'])
    ap.add_argument('--tile', type=int, default=1240)
    ap.add_argument('--stride', type=int, default=1100)
    ap.add_argument('--out', default='tmp-train/det-data')
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, 'tiles'), exist_ok=True)
    coco = {'images': [], 'annotations': [], 'categories':
            [{'id': i + 1, 'name': c} for i, c in enumerate(CLASSES)]}
    aid, iid = 1, 1
    for ds in args.scores:
        for bf in sorted(glob.glob(os.path.join(args.symbox_dir, ds, '*-boxes.json'))):
            stem = os.path.basename(bf).replace('-boxes.json', '')
            rp = os.path.join(args.render_dir, stem + '.png')
            if not os.path.exists(rp):
                print('  no render', stem)
                continue
            img = Image.open(rp).convert('L')
            W, H = img.size
            glyphs = [g for g in json.load(open(bf))['glyphs'] if g['cls'] in CLS]
            n_tile = 0
            for ty in list(range(0, H - args.tile + 1, args.stride)) + ([H - args.tile] if H > args.tile else [0]):
                for tx in list(range(0, W - args.tile + 1, args.stride)) + ([W - args.tile] if W > args.tile else [0]):
                    tid = f'{stem}_t{tx}_{ty}'
                    img.crop((tx, ty, tx + args.tile, ty + args.tile)).save(
                        os.path.join(args.out, 'tiles', tid + '.png'))
                    coco['images'].append({'id': iid, 'file_name': tid + '.png',
                                           'width': args.tile, 'height': args.tile,
                                           'page': stem, 'split': 'heldout' if ds == 'ds0005' else 'train'})
                    for g in glyphs:
                        x0, y0, x1, y1 = g['bbox']
                        if not (tx <= (x0 + x1) / 2 < tx + args.tile and
                                ty <= (y0 + y1) / 2 < ty + args.tile):
                            continue
                        bx0, by0 = max(tx, x0) - tx, max(ty, y0) - ty
                        bx1, by1 = min(tx + args.tile, x1) - tx, min(ty + args.tile, y1) - ty
                        # Min-size filter: drop clipping slivers (<4px). Stems
                        # are thin by design (~2px wide), so 'Stem' is
                        # exempt from this bound.
                        if g['cls'] != 'Stem' and (bx1 - bx0 < 4 or by1 - by0 < 4):
                            continue
                        coco['annotations'].append(
                            {'id': aid, 'image_id': iid, 'category_id': CLS[g['cls']],
                             'bbox': [bx0, by0, bx1 - bx0, by1 - by0], 'area': (bx1 - bx0) * (by1 - by0),
                             'iscrowd': 0})
                        aid += 1
                    iid += 1
                    n_tile += 1
            print(f'  {stem}: {len(glyphs)} boxes -> {n_tile} tiles', flush=True)
    json.dump(coco, open(os.path.join(args.out, 'coco.json'), 'w'))
    n_tr = sum(1 for i in coco['images'] if i['split'] == 'train')
    n_ho = len(coco['images']) - n_tr
    print(f'tiles: {n_tr} train + {n_ho} heldout = {len(coco["images"])}, '
          f'annotations: {len(coco["annotations"])}', flush=True)


if __name__ == '__main__':
    main()
