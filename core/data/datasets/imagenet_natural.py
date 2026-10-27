"""Natural distribution shifts of ImageNet as PTTA domains: ImageNet-Sketch, ImageNetV2, ImageNet-A, ImageNet-R.

CORRUPTION.TYPE lists domain names; a repeated name makes a recurring stream, and with
CORRUPTION.FRESH_VISITS each visit sees a disjoint slice of that dataset's images. Labels are ImageNet-1k
indices, so the stock 1000-way head applies unchanged (no class mask, as for ImageNet-R).
"""
import os
from .base_dataset import TTADatasetBase, DatumList
from .imagenet_c import _wnid_to_index

ROOT = "/home/rahim/exp/Data"
DOMAINS = {
    "sketch": ("imagenet-sketch/images", "wnid"),
    "v2": ("ImageNetV2/imagenetv2-matched-frequency-format-val", "index"),
    "a": ("imagenet-adversarial/imagenet-a/imagenet-a", "wnid"),
    "r": ("imagenet-rendition/imagenet-r", "wnid"),
}
EXT = (".jpeg", ".jpg", ".png")


def _items(name, wnid2idx):
    rel, kind = DOMAINS[name]
    root = os.path.join(ROOT, rel)
    if not os.path.isdir(root) and name == "r":
        root = os.path.join(ROOT, "imagenet-rendition")
    out = []
    for d in sorted(os.listdir(root)):
        full = os.path.join(root, d)
        if not os.path.isdir(full):
            continue
        if kind == "wnid":
            if d not in wnid2idx:
                continue
            label = wnid2idx[d]
        else:
            label = int(d)
        for f in sorted(os.listdir(full)):
            if f.lower().endswith(EXT):
                out.append((os.path.join(full, f), label))
    return out


class NaturalImageNet(TTADatasetBase):
    def __init__(self, cfg, all_corruption, all_severity):
        names = [all_corruption] if not isinstance(all_corruption, list) else list(all_corruption)
        bad = [n for n in names if n not in DOMAINS]
        if bad:
            raise ValueError(f"unknown natural domain(s) {bad}; known: {list(DOMAINS)}")
        wnid2idx = _wnid_to_index()
        cache, data_source = {}, []
        self.domain_id_to_name = {}
        for d_id, name in enumerate(names):
            self.domain_id_to_name[d_id] = name
            if name not in cache:
                cache[name] = _items(name, wnid2idx)
            items = cache[name]
            if cfg.CORRUPTION.FRESH_VISITS:
                occ, k = names.count(name), names[:d_id].count(name)
                items = items[k::occ]
            if 0 < cfg.CORRUPTION.NUM_EX < len(items):
                stride = len(items) / cfg.CORRUPTION.NUM_EX
                items = [items[int(i * stride)] for i in range(cfg.CORRUPTION.NUM_EX)]
            for path, label in items:
                data_source.append(DatumList(path, label, d_id))
        super().__init__(cfg, data_source)
