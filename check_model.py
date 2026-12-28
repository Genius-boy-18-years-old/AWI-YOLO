"""Check both AWI-YOLO graphs without loading datasets or weights."""

from pathlib import Path

import torch

from ultralytics import YOLO
from ultralytics.models.yolo.awi_obb import RGBIRYOLO
from ultralytics.nn.modules import WaveIBSDown

CFG = Path(__file__).resolve().parent / "ultralytics/cfg/models/11"


def check(name, loader, channels, parameters, outputs):
    model = loader(str(CFG / f"{name}.yaml")).model.cpu()
    assert sum(p.numel() for p in model.parameters()) == parameters
    assert sum(isinstance(layer, WaveIBSDown) for layer in model.modules()) == 10
    assert model.stride.tolist() == [4, 8, 16]
    x = torch.randn(2, channels, 128, 160)
    anchors = sum((128 // s) * (160 // s) for s in (4, 8, 16))
    with torch.no_grad():
        prediction = model.eval()(x)[0]
        assert prediction.shape == (2, outputs, anchors) and torch.isfinite(prediction).all()
    result = model.train()(x)
    tensors = result if channels == 3 else [*result[0], result[1]]
    sum(t.square().mean() for t in tensors).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters() if p.requires_grad)
    print(f"{name}  {parameters:,} parameters  {tuple(prediction.shape)}  OK")


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_num_threads(2)
    check("AWI-YOLO", YOLO, 3, 1835456, 14)
    check("AWI-YOLO-OBB", RGBIRYOLO, 4, 1972436, 10)
