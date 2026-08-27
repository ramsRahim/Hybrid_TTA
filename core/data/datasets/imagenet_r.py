"""ImageNet-R as a PTTA stream whose domains are real rendition styles.

Every ImageNet-R filename carries its rendition ("sketch_12.jpg",
"origami_3.jpg"), so the 30k images split into 15 natural domains -- sketch,
cartoon, painting, tattoo, sculpture, origami, embroidery, ... -- instead of
synthetic corruptions. Set CORRUPTION.TYPE to a list of style names; repeat
a style to build a recurring stream.

Labels are ImageNet-1k indices, so any stock 1000-way classifier applies.
"""

import os
import re

from .base_dataset import TTADatasetBase, DatumList
from .imagenet_c import _wnid_to_index

STYLE_RE = re.compile(r"^([a-z]+)_\d+\.jpg$")

# "misc" is the release's catch-all rather than a coherent rendition. It is
# selectable (the images exist) but is deliberately listed apart so it is
# never picked up by a wildcard over the real styles.
STYLES = ["art", "cartoon", "deviantart", "embroidery", "graffiti", "graphic",
          "origami", "painting", "sculpture", "sketch", "sticker", "tattoo",
          "toy", "videogame"]
SELECTABLE = STYLES + ["misc"]


class StyleImageNetR(TTADatasetBase):
    def __init__(self, cfg, all_corruption, all_severity):
        styles = [all_corruption] if not isinstance(all_corruption, list) else all_corruption
        unknown = [s for s in styles if s not in SELECTABLE]
        if unknown:
            raise ValueError(f"unknown ImageNet-R style(s) {unknown}; known: {SELECTABLE}")

        wnid2idx = _wnid_to_index()
        root = os.path.join(cfg.DATA_DIR, "imagenet-r")
        if not os.path.isdir(root):
            raise FileNotFoundError(root)

        # One directory walk for all styles; the tree is scanned once.
        by_style = {s: [] for s in SELECTABLE}
        for wnid in sorted(os.listdir(root)):
            if wnid not in wnid2idx:
                continue
            d = os.path.join(root, wnid)
            if not os.path.isdir(d):
                continue
            label = wnid2idx[wnid]
            for fname in sorted(os.listdir(d)):
                m = STYLE_RE.match(fname)
                if m and m.group(1) in by_style:
                    by_style[m.group(1)].append((os.path.join(d, fname), label))

        self.domain_id_to_name = {}
        data_source = []
        for i_c, style in enumerate(styles):
            items = by_style[style]
            if not items:
                raise RuntimeError(f"no images found for ImageNet-R style '{style}'")
            self.domain_id_to_name[i_c] = style
            num_ex = cfg.CORRUPTION.NUM_EX
            if 0 < num_ex < len(items):
                # Items are grouped by class, so striding keeps classes spread.
                stride = len(items) / num_ex
                items = [items[int(i * stride)] for i in range(num_ex)]
            for path, label in items:
                data_source.append(DatumList(path, label, i_c))

        super().__init__(cfg, data_source)
