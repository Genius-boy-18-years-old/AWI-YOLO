# Ultralytics AGPL-3.0 License - https://ultralytics.com/license

"""AWI-YOLO • shared DyHead and regression-guided one-way interaction."""

import torch
from torch import nn

from .conv import Conv, DWConv
from .dyhead import DyHeadBlock
from .head import OBB, Detect


class BoxToClass(nn.Module):
    """Transfer detached geometry features to classification with a learned gate."""

    def __init__(self):
        super().__init__()
        self.source_proj = Conv(48, 24, 1)
        self.context = nn.Sequential(DWConv(24, 24, (1, 3)), DWConv(24, 24, (3, 1)))
        self.target_proj = nn.Conv2d(96, 24, 1, bias=False)
        self.out_proj = nn.Conv2d(24, 96, 1, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, source, target):
        message = self.context(self.source_proj(source.detach()))
        gate = (self.target_proj(target) * message).sigmoid()
        return target + self.out_proj(gate * message)


def _prediction_tower(in_channels: int, hidden: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Sequential(DWConv(in_channels, in_channels, 3), Conv(in_channels, hidden, 1)),
        nn.Sequential(DWConv(hidden, hidden, 3), Conv(hidden, hidden, 1)),
        nn.Conv2d(hidden, out_channels, 1),
    )


class RegressionGuidedDetect(Detect):
    """Use a shared DCNv2 DyHead and lightweight per-scale classification and box towers."""

    bottleneck_width = 64
    cls_width = 96

    def __init__(self, nc: int = 80, ch: tuple[int, ...] = ()):
        if nc < 1 or not ch:
            raise ValueError("RegressionGuidedDetect requires a positive class count and at least one input level.")

        width = 128
        super().__init__(nc=nc, ch=(width,) * len(ch))
        self.conv = nn.ModuleList(Conv(c, width, 1) for c in ch)
        self.dyhead = DyHeadBlock(width)
        self.pre_bottleneck = nn.ModuleList(
            nn.Sequential(Conv(width, self.bottleneck_width, 1), Conv(self.bottleneck_width, width, 1)) for _ in ch
        )
        self.cv2 = nn.ModuleList(_prediction_tower(width, 48, 4 * self.reg_max) for _ in ch)
        self.cv3 = nn.ModuleList(_prediction_tower(width, self.cls_width, nc) for _ in ch)
        self.class_from_box = nn.ModuleList(BoxToClass() for _ in ch)

    def _fused_features(self, x: list[torch.Tensor]) -> list[torch.Tensor]:
        projected = [project(feature) for project, feature in zip(self.conv, x)]
        fused = self.dyhead(projected)
        return [bottleneck(feature) for bottleneck, feature in zip(self.pre_bottleneck, fused)]

    def _raw_predictions(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        outputs = []
        for i, feature in enumerate(features):
            regress, classify = self.cv2[i], self.cv3[i]
            box_feature = regress[1](regress[0](feature))
            cls_feature = classify[1](classify[0](feature))
            cls_refined = self.class_from_box[i](box_feature, cls_feature)
            outputs.append(torch.cat((regress[-1](box_feature), classify[-1](cls_refined)), dim=1))
        return outputs

    def forward(self, x: list[torch.Tensor]):
        outputs = self._raw_predictions(self._fused_features(x))
        if self.training:
            return outputs
        predictions = self._inference(outputs)
        return predictions if self.export else (predictions, outputs)


class RegressionGuidedOBB(RegressionGuidedDetect, OBB):
    """Apply native angle prediction and rotated decoding to the shared DyHead features.

    The inherited DyHead initializer passes the shared feature width through OBB to build cv4.
    """

    def forward(self, x: list[torch.Tensor]):
        features = self._fused_features(x)
        angle = self._predict_angles(features)
        outputs = self._raw_predictions(features)
        if self.training:
            return outputs, angle
        self.angle = angle
        prediction = torch.cat((self._inference(outputs), angle), dim=1)
        return prediction if self.export else (prediction, (outputs, angle))
