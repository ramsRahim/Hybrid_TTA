from .base_dataset import TTADatasetBase, DatumRaw
from robustbench.data import load_cifar10c, load_cifar100c


class CorruptionCIFAR(TTADatasetBase):
    def __init__(self, cfg, all_corruption, all_severity):
        all_corruption = [all_corruption] if not isinstance(all_corruption, list) else all_corruption
        all_severity = [all_severity] if not isinstance(all_severity, list) else all_severity

        self.corruptions = all_corruption
        self.severity = all_severity
        self.load_image = None
        if cfg.CORRUPTION.DATASET == "cifar10":
            self.load_image = load_cifar10c
        elif cfg.CORRUPTION.DATASET == "cifar100":
            self.load_image = load_cifar100c
        self.domain_id_to_name = {}
        data_source = []
        for i_s, severity in enumerate(self.severity):
            for i_c, corruption in enumerate(self.corruptions):
                d_name = f"{corruption}_{severity}"
                d_id = i_s * len(self.corruptions) + i_c
                self.domain_id_to_name[d_id] = d_name
                if corruption == "clean":
                    # uncorrupted test images: the no-covariate-shift arm of the factorial
                    from robustbench.data import load_cifar10, load_cifar100
                    ld = load_cifar10 if cfg.CORRUPTION.DATASET == "cifar10" else load_cifar100
                    x, y = ld(cfg.CORRUPTION.NUM_EX, "/home/rahim/exp/Data")  # local raw CIFAR test set
                else:
                    x, y = self.load_image(cfg.CORRUPTION.NUM_EX,
                                           severity,
                                           cfg.DATA_DIR,
                                           False,
                                           [corruption])
                if cfg.CORRUPTION.FRESH_VISITS:
                    # the k-th visit to a corruption sees the k-th disjoint slice of its images
                    occ = self.corruptions.count(corruption)
                    k = self.corruptions[:i_c].count(corruption)
                    x, y = x[k::occ], y[k::occ]
                for i in range(len(y)):
                    data_item = DatumRaw(x[i], y[i].item(), d_id)
                    data_source.append(data_item)

        super().__init__(cfg, data_source)
