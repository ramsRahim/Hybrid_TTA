from robustbench.model_zoo.enums import ThreatModel
from robustbench.utils import load_model


def build_model(cfg):
    if cfg.CORRUPTION.DATASET in ["cifar10", "cifar100"]:
        base_model = load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR,
                                cfg.CORRUPTION.DATASET, ThreatModel.corruptions).cuda()
    elif cfg.CORRUPTION.DATASET in ["imagenet", "imagenet_r", "imagenet_natural", "manifest"]:
        # timm zoo: ViTs and CNNs alike, pretrained ImageNet-1k classifiers.
        import timm
        base_model = timm.create_model(cfg.MODEL.ARCH, pretrained=True).cuda()
    else:
        raise NotImplementedError()

    return base_model
