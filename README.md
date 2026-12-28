# AWI-YOLO

基于非对称双分支的无人机小目标轻量化检测。此仓库基于 Ultralytics 8.3.163，保留完整模型的训练、推理计算和验证流程。两个任务都使用 P2、P3、P4，步长为 4、8、16。

| 任务 | 配置文件 | 输入与类别 | 参数量 |
|---|---|---|---:|
| VisDrone 水平框检测 | [AWI-YOLO.yaml](ultralytics/cfg/models/11/AWI-YOLO.yaml) | RGB，10 类 | 1.835456 M |
| DroneVehicle 旋转框检测 | [AWI-YOLO-OBB.yaml](ultralytics/cfg/models/11/AWI-YOLO-OBB.yaml) | RGB+IR，5 类 | 1.972436 M |

## 论文与实现

| 论文部分 | 代码 | 特征处理 |
|---|---|---|
| A · 非对称双分支与分尺度融合 | [AsymmetricDualBackbone](ultralytics/nn/modules/asymmetric_backbone.py) | VisDrone 两分支共享 RGB 输入。DroneVehicle 细节分支使用 RGB，传递分支使用 IR |
| 小波增强交叉门控融合 | [WCGF、WSR、WMSA](ultralytics/nn/modules/asymmetric_backbone.py) | P2 使用双向交叉注意力、门控和 WSR。P3、P4 使用加权融合和 WSR。P4 经 PzConv 和 SPPF 输出 |
| W · 小波门控下采样 | [WaveIBSDown、LDWT2D](ultralytics/nn/modules/wave_ibs_down.py) | 主干 8 处，颈部 2 处。可学习小波分解生成门控，3×3 逐通道卷积提取子带特征，先残差调制再空间重排 |
| I · 回归引导的单向交互检测头 | [RegressionGuidedDetect、RegressionGuidedOBB、BoxToClass](ultralytics/nn/modules/regression_guided_head.py) | 三个尺度共享 [DyHeadBlock](ultralytics/nn/modules/dyhead.py)。回归特征经停止梯度、方向卷积和动态门控后更新分类特征 |

主干中的 WSR 使用固定 Haar 基，W 中的 L-DWT2D 使用可学习滤波器。配置解析和模块注册分别位于 [tasks.py](ultralytics/nn/tasks.py) 和 [modules/__init__.py](ultralytics/nn/modules/__init__.py)。

## 环境

建议使用独立的 Python 3.10 环境，在仓库根目录执行命令。这里提供本地 `ultralytics` 包，避免在同一环境混装其他版本。先按计算平台安装相互匹配的 PyTorch、torchvision 和带编译算子的 MMCV 2.2.0。DyHead 依赖调制可变形卷积，mmcv-lite 缺少该算子。

```bash
python -m pip install -r requirements.txt
python -c "from mmcv.ops import ModulatedDeformConv2d"
python check_model.py
```

`check_model.py` 用随机输入检查两套模型的层数、参数量、输出维度及梯度，不需要数据集或预训练权重。

## 训练与验证

按 [数据集说明](data/README.md) 准备相应数据。以下命令从零训练，默认 300 轮、批量 16、随机种子 0。水平框训练使用 640 输入、自动选择优化器、早停耐心值 50。旋转框训练使用 512×640 输入、SGD、早停耐心值 100 和全精度计算。

```bash
python train.py --task detect --device 0
python val.py --task detect --device 0
python val_visdrone_native_scale.py --device 0

python train.py --task obb --device 0
python val.py --task obb --device 0
```

训练默认写入 `runs/AWI-YOLO/` 或 `runs/AWI-YOLO-OBB/`。重复训练可能自动追加编号，此时通过 `--weights` 指定对应的 `weights/best.pt`。分尺度验证仅用于 VisDrone 验证集，按原图面积统计总体、分尺度和逐类别指标。旋转框使用 [RGBIRYOLO](ultralytics/models/yolo/awi_obb.py) 和 [配对数据读取器](ultralytics/data/dronevehicle_rgb_ir.py)，通过 `val.py` 评估。

## 发布与来源

仓库只提供代码、运行配置和数据说明。训练结果、缓存和本地数据配置留在本机。自定义数据路径请写入 `*.local.yaml` 并通过 `--data` 指定。若准备发布训练所得权重，先核对检查点中的训练参数、文件路径和其他元数据。
