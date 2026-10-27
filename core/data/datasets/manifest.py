"""A stream given as an ordered manifest file ({'types': [...], 'stream': [[path, label, domain], ...]}), e.g. the
CCC prefix extracted by baselines_official/ccc_run/extract.py. Use with LOADER.SAMPLER.TYPE "sequential" so the
benchmark's own order is kept."""
import json

from .base_dataset import TTADatasetBase, DatumList


class ManifestStream(TTADatasetBase):
    def __init__(self, cfg, all_corruption, all_severity):
        m = json.load(open(cfg.CORRUPTION.MANIFEST))
        self.domain_id_to_name = {i: t for i, t in enumerate(m["types"])}
        n = cfg.CORRUPTION.NUM_EX if cfg.CORRUPTION.NUM_EX > 0 else len(m["stream"])
        data_source = [DatumList(p, int(y), int(d)) for p, y, d in m["stream"][:n]]
        super().__init__(cfg, data_source)
