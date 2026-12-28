"""Independent four-channel DroneVehicle OBB model, trainer and validator."""

from copy import copy

from ultralytics.data.dronevehicle_rgb_ir import DroneVehicleRGBIRDataset, read_pair_config
from ultralytics.models.yolo.model import YOLO
from ultralytics.models.yolo.obb.train import OBBTrainer
from ultralytics.models.yolo.obb.val import OBBValidator
from ultralytics.nn.tasks import OBBModel
from ultralytics.utils import DEFAULT_CFG, RANK


PAIRED_DEFAULTS = dict(
    mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
    degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
    bgr=0.0, close_mosaic=0, multi_scale=False, rect=False,
    amp=False, cache=False, single_cls=False, classes=None,
)


def rgb_view(batch):
    """Only display RGB, without changing the actual four-channel training batch."""
    return {**batch, "img": batch["img"][:, :3]}


class RGBIROBBModel(OBBModel):
    def __init__(self, cfg, ch=4, nc=None, verbose=True):
        if ch != 4:
            raise ValueError("RGBIROBBModel requires four channels ordered [R,G,B,IR]")
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)


class RGBIRValidator(OBBValidator):
    def build_dataset(self, img_path, mode="val", batch=None):
        self.data = read_pair_config(self.args.data)
        if self.args.single_cls or self.args.classes is not None:
            raise ValueError("Paired validation currently uses all configured classes")
        return DroneVehicleRGBIRDataset(self.data, self.args.split, self.args.imgsz)

    def plot_val_samples(self, batch, ni):
        return super().plot_val_samples(rgb_view(batch), ni)

    def plot_predictions(self, batch, preds, ni):
        return super().plot_predictions(rgb_view(batch), preds, ni)


class RGBIRTrainer(OBBTrainer):
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        overrides = {**PAIRED_DEFAULTS, **(overrides or {})}
        for key, expected in PAIRED_DEFAULTS.items():
            if overrides[key] != expected:
                raise ValueError(f"Paired OBB loader requires {key}={expected!r}; this option is not supported yet")
        if overrides.get("batch", 4) < 1:
            raise ValueError("Use a positive integer batch size; four-channel auto-batch is not supported")
        super().__init__(cfg, overrides, _callbacks)

    def get_dataset(self):
        data = read_pair_config(self.args.data)
        self.args.data = data["yaml_file"]
        return data

    def build_dataset(self, img_path, mode="train", batch=None):
        return DroneVehicleRGBIRDataset(
            self.data, mode, self.args.imgsz, augment=mode == "train", hyp=self.args,
            fraction=self.args.fraction if mode == "train" else 1.0,
        )

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = RGBIROBBModel(cfg, ch=4, nc=self.data["nc"], verbose=verbose and RANK == -1)
        if weights is not None:
            model.load(weights)
        return model

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return RGBIRValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

    def plot_training_samples(self, batch, ni):
        return super().plot_training_samples(rgb_view(batch), ni)


class RGBIRYOLO(YOLO):
    """Use this entry point for both YAML initialization and paired checkpoint validation.

    Standard single-image predict/export paths are deliberately not exposed: they
    assume three-channel BGR images. This entry point supports train and val.
    """

    def __init__(self, model, task="obb", verbose=False):
        if task != "obb":
            raise ValueError("AWI-YOLO-OBB uses rotated boxes (task='obb')")
        super().__init__(model, task="obb", verbose=verbose)
        if self.model.yaml.get("channels") != 4:
            raise ValueError("Load a AWI-YOLO-OBB YAML or its four-channel checkpoint")

    @property
    def task_map(self):
        return {"obb": {"model": RGBIROBBModel, "trainer": RGBIRTrainer, "validator": RGBIRValidator}}

    def train(self, **kwargs):
        return super().train(**{**PAIRED_DEFAULTS, **kwargs})

    def predict(self, *args, **kwargs):
        raise NotImplementedError("Use val(data=paired_yaml) for paired evaluation; ordinary RGB predict is unsupported")

    def export(self, **kwargs):
        raise NotImplementedError("Paired DyHead export requires separate backend verification")
