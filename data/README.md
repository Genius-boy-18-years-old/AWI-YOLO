# 数据集准备

两个任务分别使用独立的数据集。只运行其中一个任务时，只需准备该任务的数据。仓库不含图片、标签或训练缓存。

## VisDrone2019-DET

水平框检测使用训练集和验证集。按下列结构放置数据，或复制项目根目录的 `visdrone.yaml` 为 `visdrone.local.yaml` 并修改路径。

```text
data/
├── VisDrone2019-DET-train/
│   ├── images/
│   └── labels/
└── VisDrone2019-DET-val/
    ├── images/
    └── labels/
```

每张图对应同名的 YOLO 文本标签。每行依次为类别编号、中心点横坐标、中心点纵坐标、宽度和高度。横向量除以原图宽度，纵向量除以原图高度。转换原始 annotations 时跳过忽略区域和非评测类别，将原始类别 1～10 映射到 0～9。类别顺序见 `visdrone.yaml`。

## DroneVehicle

旋转框检测使用同名配准的 RGB 图、红外图及红外参考系 XML 标注。默认路径与 `dronevehicle.yaml` 一致。

```text
data/
├── train/train/
│   ├── trainimg/
│   ├── trainimgr/
│   └── trainlabelr/
└── val/val/
    ├── valimg/
    ├── valimgr/
    └── vallabelr/
```

模型按 R、G、B、IR 排列四个通道。读取器将原始 840×712 图像四周各裁去 100 像素，同步变换标注，得到宽 640、高 512 的输入。使用预裁剪数据时，标注也必须在裁剪后的坐标系下，并将本地配置中的 `crop_border` 调为 0。类别依次为 car、truck、bus、van、freight_car。

自定义目录可通过 `--data dronevehicle.local.yaml` 传入。两套配置的相对路径均以配置文件目录为基准。请自行按数据集的授权条件获取数据。
