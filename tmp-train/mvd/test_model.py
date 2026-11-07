"""MVD model smoke checks (run with the repo-root .venv interpreter).

1. Forward shapes: encoder feature sequence + decoder logits.
2. Overfit: one page pair, loss must fall below its start after K steps.
Neither test trains a real model; they pin the wiring the trainer needs.
"""

import sys

import torch

sys.path.insert(0, r'D:\projects\sheet-music-converter\tmp-train\mvd')

import model
from data import VOCAB

VOCAB_SIZE = len(VOCAB) + 3  # PAD, BOS, EOS


def test_forward_shapes():
    net = model.MvdNet(vocab=VOCAB_SIZE, d_model=256, layers=2)
    net.eval()
    img = torch.randn(2, 3, 256, 384)
    tgt = torch.randint(0, VOCAB_SIZE, (2, 16))
    logits = net(img, tgt)
    assert logits.shape == (2, 16, VOCAB_SIZE), logits.shape
    print('PASS forward shapes:', tuple(logits.shape))


def test_long_sequence_no_position_cap():
    # ds0188-4 carries 4414 tokens: fixed positional tables (4096)
    # crash with a device-side assert. Positions must be unbounded.
    net = model.MvdNet(vocab=VOCAB_SIZE, d_model=256, layers=1)
    net.eval()
    img = torch.randn(1, 3, 128, 128)
    tgt = torch.randint(0, VOCAB_SIZE, (1, 5000))
    with torch.no_grad():
        logits = net(img, tgt)
    assert logits.shape == (1, 5000, VOCAB_SIZE), logits.shape
    print('PASS long sequence: 5000 positions, no cap')


def test_causal_no_peek():
    # Same prefix + different suffix must give identical prefix logits.
    net = model.MvdNet(vocab=VOCAB_SIZE, d_model=256, layers=2)
    net.eval()
    img = torch.randn(1, 3, 256, 384)
    a = torch.randint(0, VOCAB_SIZE, (1, 16))
    b = a.clone()
    b[0, 8:] = (b[0, 8:] + 1) % VOCAB_SIZE
    with torch.no_grad():
        la = net(img, a)
        lb = net(img, b)
    assert torch.equal(la[0, :8], lb[0, :8]), 'decoder peeks at future tokens'
    print('PASS causal mask')


def test_overfit_one_sample():
    torch.manual_seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = model.MvdNet(vocab=VOCAB_SIZE, d_model=256, layers=2).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
    img = torch.randn(1, 3, 256, 384, device=device)
    tgt = torch.randint(0, VOCAB_SIZE, (1, 32), device=device)
    with torch.no_grad():
        start = net.loss(img, tgt).item()
    for _ in range(30):
        opt.zero_grad()
        loss = net.loss(img, tgt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        end = net.loss(img, tgt).item()
    assert end < start, (start, end)
    print('PASS overfit: %.4f -> %.4f on %s' % (start, end, device))


if __name__ == '__main__':
    test_forward_shapes()
    test_long_sequence_no_position_cap()
    test_causal_no_peek()
    test_overfit_one_sample()
    print('ALL MODEL TESTS PASSED')
