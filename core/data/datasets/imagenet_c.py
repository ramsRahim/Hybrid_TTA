"""ImageNet-C as a PTTA stream (lazy, path-based; ViT/ResNet backbones).

Expects the standard ImageNet-C layout under cfg.DATA_DIR:
    ImageNet-C/<corruption>/<severity>/<wnid>/<image>.JPEG
Labels are ImageNet-1k indices, i.e. the rank of the wnid among the 1000
sorted training wnids, so a stock 1000-way classifier can be evaluated on
any class subset of the tree.
"""

import os

from .base_dataset import TTADatasetBase, DatumList

WNID_LIST_ENV = "IMAGENET_TRAIN_DIR"
_DEFAULT_WNID_DIRS = [
    "/home/rahim/exp/Data/imagenet/train",
    "/home/rahim/exp/Data/imagenet_full/train",
]


def _wnid_to_index():
    candidates = [os.environ[WNID_LIST_ENV]] if WNID_LIST_ENV in os.environ else []
    candidates += _DEFAULT_WNID_DIRS
    for d in candidates:
        if os.path.isdir(d):
            wnids = sorted(w for w in os.listdir(d) if w.startswith("n"))
            if len(wnids) == 1000:
                return {w: i for i, w in enumerate(wnids)}
    raise RuntimeError(
        "Could not locate the 1000-class ImageNet train directory needed for "
        f"wnid->index mapping; set ${WNID_LIST_ENV}.")


class CorruptionImageNet(TTADatasetBase):
    def __init__(self, cfg, all_corruption, all_severity):
        all_corruption = [all_corruption] if not isinstance(all_corruption, list) else all_corruption
        all_severity = [all_severity] if not isinstance(all_severity, list) else all_severity

        wnid2idx = _wnid_to_index()
        root = os.path.join(cfg.DATA_DIR, "ImageNet-C")
        self.domain_id_to_name = {}
        data_source = []

        for i_s, severity in enumerate(all_severity):
            for i_c, corruption in enumerate(all_corruption):
                d_id = i_s * len(all_corruption) + i_c
                self.domain_id_to_name[d_id] = f"{corruption}_{severity}"
                d_root = os.path.join(root, corruption, str(severity))
                if not os.path.isdir(d_root):
                    raise FileNotFoundError(d_root)

                # Grouped by class, so striding below keeps classes balanced.
                items = []
                for wnid in sorted(os.listdir(d_root)):
                    if wnid not in wnid2idx:
                        continue
                    label = wnid2idx[wnid]
                    c_dir = os.path.join(d_root, wnid)
                    for fname in sorted(os.listdir(c_dir)):
                        items.append((os.path.join(c_dir, fname), label))

                num_ex = cfg.CORRUPTION.NUM_EX
                if 0 < num_ex < len(items):
                    stride = len(items) / num_ex
                    items = [items[int(i * stride)] for i in range(num_ex)]

                for path, label in items:
                    data_source.append(DatumList(path, label, d_id))

        super().__init__(cfg, data_source)
