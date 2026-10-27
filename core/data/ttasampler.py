import numpy as np
from torch.utils.data.sampler import Sampler
from .datasets.base_dataset import DatumBase
from typing import List
from collections import defaultdict
from numpy.random import dirichlet
import hashlib, logging


def _log_order(final_indices):
    # fingerprint of the exact arrival order, so an external harness fed a dumped stream can be
    # checked against the run it is meant to match
    h = hashlib.md5(np.asarray(final_indices, dtype=np.int64).tobytes()).hexdigest()
    logging.getLogger('TTA.sampler').info(f'[sampler] order_md5={h} n={len(final_indices)}')


class LabelDirichletDomainSequence(Sampler):
    def __init__(self, data_source: List[DatumBase], gamma, batch_size, slots=None):

        self.domain_dict = defaultdict(list)
        self.classes = set()
        for i, item in enumerate(data_source):
            self.domain_dict[item.domain].append(i)
            self.classes.add(item.label)
        self.domains = list(self.domain_dict.keys())
        self.domains.sort()

        self.data_source = data_source
        self.gamma = gamma
        self.batch_size = batch_size
        # Label values, not a 0..N-1 range: ImageNet-C streams carry sparse
        # ImageNet-1k indices, and indexing by position would drop every
        # sample whose label exceeds the number of distinct classes.
        self.class_list = sorted(self.classes)
        self.num_class = len(self.class_list)
        # The slot count controls how strongly correlated the stream is, and
        # tying it to the class count does NOT transfer across label-space
        # sizes. With gamma=0.1 each class concentrates into a couple of slots
        # regardless of how many exist, so raising the slot count thins each
        # class WITHIN a slot until batches go i.i.d.: on 1000-class
        # ImageNet-C with 50 images per class, 1000 slots yields ~60 distinct
        # labels per 64-sample batch (i.e. no correlation at all), 100 yields
        # ~19, and 10 yields ~4-6 -- the same regime CIFAR-10 sits in under
        # the original protocol. We therefore set the slot count so that the
        # CORRELATION is comparable across benchmarks rather than the slot
        # count itself, and expose it explicitly.
        if slots is not None:
            self.num_slots = slots
        else:
            self.num_slots = self.num_class if self.num_class <= 100 else 100

    def __len__(self):
        return len(self.data_source)

    def __iter__(self):
        final_indices = []
        for domain in self.domains:
            indices = np.array(self.domain_dict[domain])
            labels = np.array([self.data_source[i].label for i in indices])

            class_indices = [np.argwhere(labels == y).flatten() for y in self.class_list]
            slot_indices = [[] for _ in range(self.num_slots)]

            label_distribution = dirichlet([self.gamma] * self.num_slots, self.num_class)

            for c_ids, partition in zip(class_indices, label_distribution):
                for s, ids in enumerate(np.split(c_ids, (np.cumsum(partition)[:-1] * len(c_ids)).astype(int))):
                    slot_indices[s].append(ids)

            for s_ids in slot_indices:
                permutation = np.random.permutation(range(len(s_ids)))
                ids = []
                for i in permutation:
                    ids.extend(s_ids[i])
                final_indices.extend(indices[ids])

        _log_order(final_indices)
        return iter(final_indices)


class DomainSequenceIID(Sampler):
    """Domains still arrive in order, but labels within a domain are i.i.d.

    The control for any method that exploits within-batch label structure:
    it removes the temporal label correlation of the PTTA protocol while
    keeping the domain sequence (and therefore the distribution shift)
    identical.
    """

    def __init__(self, data_source: List[DatumBase]):
        self.domain_dict = defaultdict(list)
        for i, item in enumerate(data_source):
            self.domain_dict[item.domain].append(i)
        self.domains = sorted(self.domain_dict.keys())
        self.data_source = data_source

    def __len__(self):
        return len(self.data_source)

    def __iter__(self):
        final_indices = []
        for domain in self.domains:
            idx = np.array(self.domain_dict[domain])
            final_indices.extend(idx[np.random.permutation(len(idx))])
        _log_order(final_indices)
        return iter(final_indices)


class ClassEpisodeStream(Sampler):
    """Class-composition stress stream: rotating episodes of K classes.

    All loaded domains are pooled (e.g. the 15 ImageNet-C corruptions at one severity), so the visual shift is
    stationary across the stream while the class composition changes every `episode` images. Episode e draws
    `episode` images from the pooled images of K classes (the e-th block of a seeded class permutation, wrapping
    around); within an episode images are shuffled. When an episode needs more images than its class pool holds,
    the pool is reshuffled and reused, and the reuse factor is logged. `shuffled=True` is the control: the SAME
    multiset of indices in one global random order, which removes the class concentration but nothing else.
    """

    def __init__(self, data_source: List[DatumBase], k_classes, episode, total, shuffled=False):
        self.by_class = defaultdict(list)
        for i, item in enumerate(data_source):
            self.by_class[item.label].append(i)
        self.classes = sorted(self.by_class)
        self.k, self.episode, self.total, self.shuffled = k_classes, episode, total, shuffled
        assert total % episode == 0, (total, episode)

    def __len__(self):
        return self.total

    def __iter__(self):
        perm = np.random.permutation(self.classes)
        out, reuse = [], []
        for e in range(self.total // self.episode):
            cls = [perm[(e * self.k + j) % len(perm)] for j in range(self.k)]
            pool = np.concatenate([self.by_class[c] for c in cls])
            reps = int(np.ceil(self.episode / len(pool)))
            ids = np.concatenate([pool[np.random.permutation(len(pool))] for _ in range(reps)])[:self.episode]
            reuse.append(self.episode / len(pool))
            out.extend(ids[np.random.permutation(len(ids))].tolist())
        if self.shuffled:
            out = [out[i] for i in np.random.permutation(len(out))]
        logging.getLogger('TTA.sampler').info(
            f'[sampler] class episodes K={self.k} L={self.episode} total={self.total} shuffled={self.shuffled} '
            f'pool/episode={self.episode / max(reuse):.0f}-{self.episode / min(reuse):.0f} '
            f'mean reuse={np.mean(reuse):.2f}')
        _log_order(out)
        return iter(out)


def build_sampler(
        cfg,
        data_source: List[DatumBase],
        **kwargs
):
    if cfg.LOADER.SAMPLER.TYPE == "temporal":
        kwargs.setdefault("slots", cfg.LOADER.SAMPLER.SLOTS or None)
        return LabelDirichletDomainSequence(data_source, cfg.LOADER.SAMPLER.GAMMA, cfg.TEST.BATCH_SIZE, **kwargs)
    elif cfg.LOADER.SAMPLER.TYPE == "iid":
        return DomainSequenceIID(data_source)
    elif cfg.LOADER.SAMPLER.TYPE == "sequential":
        from torch.utils.data import SequentialSampler
        _log_order(list(range(len(data_source))))
        return SequentialSampler(data_source)
    elif cfg.LOADER.SAMPLER.TYPE in ("episodes", "episodes_shuffled"):
        sc = cfg.LOADER.SAMPLER
        return ClassEpisodeStream(data_source, sc.EP_CLASSES, sc.EP_LEN, sc.EP_TOTAL,
                                  shuffled=sc.TYPE == "episodes_shuffled")
    else:
        raise NotImplementedError()
