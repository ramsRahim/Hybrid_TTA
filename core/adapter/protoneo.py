"""ProtoNEO-TTA: cache-conditioned latent re-centering, fully forward-only.

No backprop, no optimizer, no BN statistic updates: the source model stays
frozen in eval mode. The adaptation is a latent mean-shift correction
h_hat = h - delta on the penultimate features, which for the (frozen) linear
classifier reduces to a logit-bias correction:

    logits_neo = logits_raw - W @ delta

Modes (cfg.ADAPTER.PROTONEO.MODE) form the ablation ladder of
ProtoNEO_Method.md section 7:
  "neo"          - one global frequency-weighted EMA feature mean
  "neo_balanced" - one global class-balanced mean (label-shift robust)
  "proto"        - prototype-conditioned means retrieved by wavelet signature
"""

import math
import os
from collections import deque

import torch
import torch.nn as nn

from .base_adapter import BaseAdapter


class _Prototype:
    """One cached domain: wavelet key + class-balanced feature statistics."""

    def __init__(self, key, num_class, feat_dim, device, step, key_var=None):
        self.key = key.clone()                                   # raw signature space
        # Diagonal signature covariance: routing by normalized squared
        # Mahalanobis distance is dimension- and benchmark-free, where an
        # L2 threshold has to be recalibrated per dataset.
        self.key_var = torch.ones_like(key) if key_var is None else key_var.clone()
        self.key_n = 0
        # Per-normalization-site running statistics (deep cache), filled
        # lazily on the first forward that routes here.
        self.deep_mu = None    # E[x] per site
        self.deep_sq = None    # E[x^2] per site
        self.deep_n = 0        # count behind the blend weight (may include an inherited share)
        self.deep_own = 0      # samples this entry itself has folded in (hierarchical shrinkage)
        self.class_mean = (torch.zeros(num_class, feat_dim, device=device)
                           if feat_dim else None)
        self.class_count = torch.zeros(num_class, device=device)
        self.update_count = torch.zeros(num_class, device=device)
        self.hist = torch.zeros(num_class, device=device)        # EMA label histogram
        self.mu_freq = None                # frequency-weighted mean (shrink target)
        self.freq_updates = 0
        self.reliability = 0.5
        self.n_effective = 0.0
        self.last_used = step


class _ProtoMemView:
    """Lets the runners' `tta_model.mem.get_occupancy()` display the cache size."""

    def __init__(self, adapter):
        self._adapter = adapter

    def get_occupancy(self):
        return len(self._adapter.prototypes)


class ProtoNEO(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        super().__init__(cfg, model, optimizer)
        pcfg = cfg.ADAPTER.PROTONEO

        self.mode = pcfg.MODE
        assert self.mode in ("neo", "neo_balanced", "proto"), self.mode
        self.num_class = cfg.CORRUPTION.NUM_CLASS
        assert self.num_class > 0, "CORRUPTION.NUM_CLASS must be set by the dataset yaml"

        self.max_prototypes = pcfg.NUM_PROTOTYPES
        self.feat_momentum = pcfg.FEAT_MOMENTUM
        self.key_momentum = pcfg.KEY_MOMENTUM
        self.smooth_rho = pcfg.SMOOTH_RHO
        self.sig_momentum = pcfg.SIG_MOMENTUM
        self.tau_new = pcfg.TAU_NEW
        self.warmup_samples = pcfg.WARMUP_SAMPLES
        self.count_prior = pcfg.COUNT_PRIOR
        self.conf_margin = pcfg.CONF_MARGIN
        self.shrink_prior = pcfg.SHRINK_PRIOR
        self.fusion_temp = pcfg.FUSION_TEMP
        self.lambda_min = pcfg.LAMBDA_MIN
        self.lambda_max = pcfg.LAMBDA_MAX
        self.lambda_fixed = pcfg.LAMBDA_FIXED
        self.gamma = pcfg.GAMMA
        self.neg_margin = pcfg.NEG_MARGIN
        self.tau_neg = pcfg.TAU_NEG
        self.rel_momentum = pcfg.RELIABILITY_MOMENTUM
        self.marginal_rho = pcfg.MARGINAL_RHO
        self.signature = pcfg.SIGNATURE
        self.lame_knn = pcfg.LAME_KNN
        self.lame_post = pcfg.LAME_POST
        self.deep = pcfg.DEEP
        self.deep_prior = pcfg.DEEP_PRIOR
        self.deep_max_weight = pcfg.DEEP_MAX_WEIGHT
        self.deep_momentum = pcfg.DEEP_MOMENTUM
        self.auto_rate = pcfg.AUTO_RATE
        self.rate_base = pcfg.RATE_BASE
        self.rate_exp = pcfg.RATE_EXP
        self.rate_min = pcfg.RATE_MIN
        self.rate_max = pcfg.RATE_MAX
        self._cls_marg = None    # CUMULATIVE predicted-class marginal over the whole
        self._cls_n = 0          # stream -- the short EMA above tracks the local
        #                          Dirichlet blob, not the task's class inventory
        self._rate_log = (0, 0.0, 0.0)
        self.deep_batch_prior = pcfg.DEEP_BATCH_PRIOR
        self.deep_min_batch = pcfg.DEEP_MIN_BATCH
        self.vit_blocks = pcfg.VIT_BLOCKS
        self._vit_mode = False
        self._vit_ref = None
        self.ln_mean_only = pcfg.LN_MEAN_ONLY
        self.site_gates = str(pcfg.SITE_GATES)
        assert self.site_gates in ("", "soft", "restricted"), self.site_gates
        self._support = {}         # per-site draw support, SITE_GATES only
        self._gate = []            # per-site-index gate, SITE_GATES only
        self.site_file = pcfg.SITE_FILE
        self._site_provenance = None
        self.site_family = pcfg.SITE_FAMILY
        self.site_rule = pcfg.SITE_RULE          # "" | "last_third" | "probe"
        self.var_blend = pcfg.DEEP_VAR_BLEND
        self.estimator = pcfg.ESTIMATOR
        assert self.estimator in ("history", "batch"), self.estimator
        self.fixed_strength = float(pcfg.FIXED_STRENGTH)
        self._shift_log = {}       # per-site applied normalized displacement, for time-course diagnostics
        arch = cfg.MODEL.ARCH.lower()
        self._backbone_key = ("vit" if "vit" in arch else "resnet50" if "resnet50" in arch
                              else "resnext" if "resnext" in arch else "wrn")
        # H2: shift-coordinate transport. "affine" replaces the moment blend at
        # BN sites by z' = m_t - a*theta + exp(-a*phi)*(z - m_t) followed by the
        # SOURCE normalization; VIT_SCALE adds the same log-scale transport to
        # the ViT block correction, which is otherwise mean-only.
        self.transport = pcfg.TRANSPORT
        assert self.transport in ("linear", "affine"), self.transport
        self.vit_scale = pcfg.VIT_SCALE
        self.phi_max = pcfg.PHI_MAX
        self._vit_ref_var = None          # reference variance per site (VIT_SCALE only)
        if self.site_rule == "probe" and not self.site_file:
            # the blob-control, pooled-family probe file for this backbone
            self.site_file = os.path.join("ckpt", "ln_stats", f"sites_{self._backbone_key}_blob.pt")
            self.site_family = "all"
        # H6: the classifier input as one more cached site (feature-space
        # correction against a clean-source reference; see _install_final_site).
        self.final_site = pcfg.FINAL_SITE
        self.final_weight = pcfg.FINAL_SITE_WEIGHT
        self.final_scale = pcfg.FINAL_SITE_SCALE
        self.final_ref_mode = pcfg.FINAL_SITE_REF
        assert self.final_ref_mode in ("source", "zero"), self.final_ref_mode
        self.final_site_file = pcfg.FINAL_SITE_FILE
        self._final_ref = None
        self._final_idx = None
        # The last-layer re-centering term (and everything that exists only
        # to serve it: class means, its logit shift, the marginal-entropy
        # reliability score) is off when its fused weight is 1. The method
        # is then the deep cache alone, and a prototype is evicted by recency.
        self.last_layer = self.mode != "proto" or self.lambda_fixed < 1.0
        self.spawn_inherit = pcfg.SPAWN_INHERIT
        self.hier_prior = pcfg.HIER_PRIOR    # n_delta; 0 = the entry's own state is applied as is
        # Routing diagnostics: the entry used for the last batch, and an
        # optional oracle that routes by the true domain id (set per batch
        # by the driver) instead of the signature. Diagnostic only.
        self.last_entry = -1
        self.oracle_domain = None
        self._oracle_map = {}
        self.tau_mode = pcfg.TAU_MODE
        self.tau_k = pcfg.TAU_K
        self.tau_warm = pcfg.TAU_WARM
        self._tau_obs = []
        self._tau_auto = None
        self._global_mu = None   # stream-wide site moments (warm-start prior)
        self._global_sq = None
        self._global_n = 0
        self._site_selected = None
        if self.site_file:
            blob = torch.load(self.site_file, map_location="cpu")
            fam = pcfg.SITE_FAMILY
            by_fam = blob.get("selected_by_family") or {}
            if fam != "all" and fam in by_fam:
                self._site_selected = set(by_fam[fam])
            else:
                self._site_selected = set(blob["selected"])
            if self.site_gates:
                sup = blob.get("support")
                assert sup, f"SITE_GATES needs per-draw support in {self.site_file}"
                hard = set(blob["selected"])
                if self.site_gates == "restricted":
                    # g_l = H_l * v_l: soften an uncertain site the hard rule
                    # already kept, but never admit one it rejected.
                    self._support = {k: v for k, v in sup.items()
                                     if v > 0.0 and k in hard}
                else:
                    self._support = {k: v for k, v in sup.items() if v > 0.0}
                self._site_selected = set(self._support)
            import hashlib
            with open(self.site_file, "rb") as _f:
                _md5 = hashlib.md5(_f.read()).hexdigest()
            self._site_provenance = {
                "file": self.site_file, "md5": _md5,
                "gates": self.site_gates or "hard",
                "n_selected": len(self._site_selected),
                "sites": sorted(self._site_selected),
                "support": {k: round(float(v), 3) for k, v in self._support.items()},
            }
            self.logger.info(f"[ProtoNEO] CALIBRATION {self._site_provenance}")
        self.vit_blocks = list(pcfg.VIT_BLOCKS)
        self.vit_variant = pcfg.VIT_VARIANT
        # Reduction axes of a ViT block statistic (T8 control). pos = one mean per token position
        # (the method); pooled+cls = a CLS-token mean plus one mean over patch tokens; pooled = one mean
        # over all tokens. The source reference is reduced over the SAME axes from the per-position reference.
        self.vit_stat = pcfg.VIT_STAT
        assert self.vit_stat in ("pos", "pooled", "pooled+cls"), self.vit_stat
        self.vit_lambda = float(pcfg.VIT_LAMBDA)
        self.eff_count = bool(pcfg.EFF_COUNT)
        self.reset_on_revisit = bool(pcfg.RESET_ON_REVISIT)
        self._src_moments = None   # per-site source initialisation, for the reset arm
        self._deep_mods = []       # hooked BN modules, in site order
        # effective sample size of a per-sample EMA at rate eta
        self._n_eff = (2.0 - self.deep_momentum) / self.deep_momentum if self.deep_momentum > 0 else float('inf')
        self.vit_ref_degrade = pcfg.VIT_REF_DEGRADE
        self._deep_batch_trust = 1.0
        self.route = pcfg.ROUTE
        assert self.route in ("l2", "maha"), self.route
        self.tau_maha = pcfg.TAU_MAHA
        self.key_var_prior = pcfg.KEY_VAR_PRIOR
        self.recency_halflife = pcfg.RECENCY_HALFLIFE

        # Penultimate features are captured from the input of the last linear
        # layer, so the correction needs no assumptions about the backbone
        # beyond "linear classifier head" (WRN: .fc, ResNeXt: .classifier).
        self.classifier_layer = None
        for _, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                self.classifier_layer = module
        assert self.classifier_layer is not None, "no linear classifier head found"
        self._holder = {}

        def _hook(_module, inputs, _output):
            self._holder["feat"] = inputs[0].detach()

        self.classifier_layer.register_forward_hook(_hook)

        # Feature dim from the head when it exposes one, so a prototype can be
        # spawned before the first forward (warm-up 0); confirmed lazily.
        self.feat_dim = getattr(self.classifier_layer, "in_features", None)
        self.global_class_mean = None      # [C, D]
        self.global_class_count = None     # [C]
        self.global_update_count = None    # [C]
        self.mu_neo = None                 # [D], ungated frequency-weighted mean
        self.sig_m = None                  # [S], EMA of signatures
        self.sig_m2 = None                 # [S], EMA of squared signatures
        self.sig_smooth = None             # [S], smoothed retrieval query
        self.pbar_raw = None               # [C], running marginal prediction
        self.pbar_neo = None               # [C], running marginal after correction

        self.prototypes = []
        self._deep_sites = []
        self._deep_active = None
        self._deep_record = None
        self._ln_mode = False
        self._ln_global_mu = None      # stream-wide reference, LayerNorm path
        self._ln_global_sq = None
        self._ln_global_n = 0
        self._ln_src = None
        self._vit_mode = False
        self._vit_ref = None
        self._global_proto = None
        if self.deep:
            if self._install_deep_sites() == 0:
                raise NotImplementedError(
                    "DEEP found no BatchNorm or LayerNorm sites to cache")
        if self.final_site:
            self._install_final_site()
        self.neg_cache = deque(maxlen=pcfg.NEG_CACHE_SIZE)
        self.total_seen = 0
        self.gated_seen = 0
        self.step = 0
        self.spawn_count = 0
        self.mem = _ProtoMemView(self)

    def configure_model(self, model: nn.Module):
        # Fully forward-only: freeze everything (BaseAdapter then sets
        # self.optimizer = None) and keep source BN statistics.
        model.requires_grad_(False)
        model.eval()
        return model

    # ------------------------------------------------------------------ #
    # deep cache: per-domain statistics at every normalization site       #
    # ------------------------------------------------------------------ #

    def _install_deep_sites(self):
        """Patch each BatchNorm to normalize with cached domain statistics.

        The correction generalizes the last-layer mean shift to every depth:
        a site normalizes with a blend of the frozen source statistics and
        the active prototype's running statistics for that site. A cold
        prototype has blend weight 0 and is exactly the source model.

        Statistics are recorded under the corrections applied upstream. That
        is deliberate -- it makes the pass a fixed-point step toward "every
        site sees inputs distributed as the source model expects", which is
        the same self-consistency batch-statistic adaptation relies on.
        """
        self._deep_sites = []
        if self.site_rule == "last_third":
            # One architecture-agnostic rule: correct the last third of the
            # network's candidate sites, in forward order. No probe, no labels,
            # no clean images, no shift-family prior.
            names = [n for n, m in self.model.named_modules()
                     if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
            keep = names[-math.ceil(len(names) / 3):]
            self._site_selected = set(keep)
            self.logger.info(f"[ProtoNEO] site rule last_third: {len(keep)}/{len(names)} BN sites")
        for mod_name, module in self.model.named_modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                if self._site_selected is not None and mod_name not in self._site_selected:
                    continue
                idx = len(self._deep_sites)
                module.register_buffer("src_mean", module.running_mean.clone())
                module.register_buffer("src_var", module.running_var.clone())
                module.forward = self._deep_forward(module, idx)
                self._deep_sites.append(module.num_features)
                self._deep_mods.append(module)
                # SITE_GATES weights a site by the fraction of probe draws that
                # selected it. Without this the CNN path leaves self._gate empty
                # and every gate rule silently degrades to the hard one.
                if self.site_gates:
                    self._gate.append(self._support.get(mod_name, 1.0))
        if self._deep_sites:
            self.logger.info(
                f"[ProtoNEO] deep cache over {len(self._deep_sites)} BatchNorm sites "
                f"({sum(self._deep_sites)} channels total)")
            return len(self._deep_sites)
        if self.vit_blocks and _transformer_blocks(self.model) is not None:
            return self._install_vit_block_sites()
        return self._install_deep_ln_sites()

    def _load_ln_source_stats(self):
        """Source statistics at LN sites, if a calibration file exists.

        BatchNorm ships these in its buffers; LayerNorm ships none, so they
        come from one offline pass over unlabeled clean images
        (`calibrate_ln_stats.py`). Without them the correction has to aim at
        the stream's own global distribution -- an average over corrupted
        domains rather than anything the network expects -- which measurably
        hurts (30.74 vs 32.24 on Tiny-ImageNet-C).
        """
        path = os.path.join(self.cfg.CKPT_DIR, "ln_stats",
                            f"{self.cfg.MODEL.ARCH}.pt")
        if not os.path.isfile(path):
            self.logger.info(
                f"[ProtoNEO] no LN source stats at {path}; falling back to the "
                "stream-global reference (see calibrate_ln_stats.py)")
            return None
        blob = torch.load(path, map_location="cuda")
        self.logger.info(
            f"[ProtoNEO] LN source stats from {blob['n_images']} clean images")
        return ([m.cuda() for m in blob["mu"]], [q.cuda() for q in blob["sq"]])

    def _install_vit_block_sites(self):
        """Late-block positional cache for ViT-family backbones.

        The oracle layer sweep found: (1) correctable signal lives at the
        residual stream of the LAST few blocks, (2) correcting early blocks
        is actively harmful, (3) per-position means beat per-channel means,
        and every image updates every position, so positional statistics are
        not sample-starved online. The correction maps the cached domain
        statistic onto a clean reference calibrated once from unlabeled
        images (calibrate_vit_blocks.py).
        """
        tag = f"_deg{self.vit_ref_degrade}" if self.vit_ref_degrade else ""
        path = self.cfg.ADAPTER.PROTONEO.VIT_REF_FILE or os.path.join(
            self.cfg.CKPT_DIR, "ln_stats", f"{self.cfg.MODEL.ARCH}_blocks{tag}.pt")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"ViT block cache needs clean reference stats at {path}; "
                "run calibrate_vit_blocks.py")
        blob = torch.load(path, map_location="cuda")
        key = "pos" if (self.vit_variant == "pos" or self.vit_stat != "pos") else "raw"
        sq_blob = None
        if self.vit_scale:
            # The reference SCALE lives in a separate file so the mean-only
            # reference (and hence the VIT_SCALE=False path) stays untouched.
            sq_path = path[:-3] + "_sq.pt"
            if not os.path.isfile(sq_path):
                raise FileNotFoundError(
                    f"VIT_SCALE needs the reference second moment at {sq_path}; "
                    f"run calibrate_vit_blocks.py --out {sq_path}")
            sq_blob = torch.load(sq_path, map_location="cuda")
            self._vit_ref_var = []
        blocks = _transformer_blocks(self.model)
        vit_blocks = list(self.vit_blocks)
        if self.site_rule == "last_third":
            nb = len(blocks)
            vit_blocks = list(range(nb - math.ceil(nb / 3), nb))
            self.logger.info(f"[ProtoNEO] site rule last_third: blocks {vit_blocks}")
        elif self.site_rule == "two_thirds":
            # fixed depth-fraction rule: the last two-thirds of the blocks (12 -> 4..11, 24 -> 8..23)
            nb = len(blocks)
            vit_blocks = list(range(nb - round(2 * nb / 3), nb))
            self.logger.info(f"[ProtoNEO] site rule two_thirds: blocks {vit_blocks} of {nb}")
        elif self._site_selected is not None:
            vit_blocks = sorted(int(n.replace("block", "")) for n in self._site_selected
                                if n.startswith("block"))
            self.logger.info(f"[ProtoNEO] site file overrides VIT_BLOCKS -> {vit_blocks}")
        self.vit_blocks = vit_blocks
        self._vit_ref = []
        self._deep_sites = []
        self._vit_mode = True
        for site_i, block_i in enumerate(self.vit_blocks):
            ref = blob[key][block_i].cuda()
            if self.vit_stat == "pooled":
                ref = ref.mean(dim=0, keepdim=True)                       # (1, C): all tokens
            elif self.vit_stat == "pooled+cls":
                ref = torch.stack([ref[0], ref[1:].mean(dim=0)])          # (2, C): CLS, patch mean
            self._vit_ref.append(ref)
            self._gate.append(self._support.get(f"block{block_i}", 1.0))
            if sq_blob is not None:
                # variance from the sq file's OWN mean, so it is self-consistent
                mu_r, sq_r = sq_blob[key][block_i].cuda(), sq_blob[key + "_sq"][block_i].cuda()
                self._vit_ref_var.append(torch.clamp(sq_r - mu_r.pow(2), min=1e-5))
            blocks[block_i].register_forward_hook(self._vit_block_hook(site_i))
            self._deep_sites.append(int(self._vit_ref[-1].numel()))
        self.logger.info(
            f"[ProtoNEO] ViT block cache: blocks {list(self.vit_blocks)}, "
            f"variant={self.vit_variant}, reference from {blob['n_images']} "
            f"clean images{tag}" + (", scale transport ON" if self.vit_scale else ""))
        return len(self._deep_sites)

    def _vit_block_hook(self, idx):
        def hook(_module, _inputs, out):
            dims = 0 if self.vit_variant == "pos" else (0, 1)   # (N, C) | (C,)
            if self.vit_stat == "pooled":
                stat = out.mean(dim=(0, 1)).unsqueeze(0)
            elif self.vit_stat == "pooled+cls":
                stat = torch.stack([out[:, 0].mean(dim=0), out[:, 1:].mean(dim=(0, 1))])
            else:
                stat = out.mean(dim=dims)
            if self._deep_record is not None:
                # The second raw moment is only kept when the scale is
                # transported; the mean-only path records a placeholder.
                sq = (out.pow(2).mean(dim=dims).detach() if self.vit_scale
                      else torch.zeros(1, device=out.device))
                self._deep_record[idx] = (stat.detach(), sq)
            proto = self._deep_active
            if proto is None or proto.deep_mu is None:
                return out                                  # cold entry: identity
            n_b = min(proto.deep_n, self._n_eff) if self.eff_count else proto.deep_n
            a = min(self.deep_max_weight, n_b / (n_b + self.deep_prior))
            if self.fixed_strength >= 0.0:
                a = self.fixed_strength
            # VIT_LAMBDA scales the INTERMEDIATE correction only; the final
            # feature site keeps its own strength, so lambda = 0 is final-only.
            a = self.vit_lambda * a
            if self.site_gates and idx < len(self._gate):
                a = a * self._gate[idx]
            if a <= 0.0:
                return out
            m_j, sq_j = self._applied_state(proto, idx)
            if self.estimator == "batch":
                m_j = stat            # the current batch's own per-position mean (mechanism ablation)
            delta = m_j - self._vit_ref[idx]
            self._shift_log[idx] = float((a * delta).norm() / (self._vit_ref[idx].norm() + 1e-12))
            if not self.vit_scale:
                if self.vit_stat == "pooled":
                    return out - a * delta                       # (1, C) broadcasts over tokens
                if self.vit_stat == "pooled+cls":
                    full = delta[1].unsqueeze(0).expand(out.shape[1], -1).clone()
                    full[0] = delta[0]                           # CLS token gets its own displacement
                    return out - a * full
                if self.vit_variant == "pos":
                    delta = delta[:out.shape[1]]
                return out - a * delta
            # H2 scale transport: H' = M_ref*a + (1-a)*M_j + exp(-a*phi)*(H - M_j),
            # phi = log sigma_j - log sigma_ref per position/channel.
            var_j = torch.clamp(sq_j - m_j.pow(2), min=1e-5)
            phi = self._log_scale_shift(self._vit_ref_var[idx], var_j, 0.0)
            if self.vit_variant == "pos":
                n = out.shape[1]
                m_j, delta, phi = m_j[:n], delta[:n], phi[:n]
            return m_j - a * delta + torch.exp(-a * phi) * (out - m_j)
        return hook

    def _install_final_site(self):
        """H6: the classifier's INPUT feature as one more cached site.

        The penultimate (CNN) / CLS (ViT) representation is where a rendition
        shift lives, but it is also the most content-dominated site of all, so
        it never survives the probe. This makes it an explicit, gated site of
        the same cache: per-domain running raw moments (E[h], E[h^2]) recorded
        by the classifier's forward pre-hook, an EMA at the same per-sample
        rate as every other site, and a correction applied to the FEATURE
        before the head (not a logit shift):

            h' = h - a_f (m_j - m_ref),     a_f = min(1, w * a),
            a  = min(A_max, n_j / (n_j + n0))   (the deep blend of the entry)

        with m_ref the mean of the same feature on unlabeled clean SOURCE
        images (calibrate_final_site.py), or 0 for the NEO-style re-centering
        (FINAL_SITE_REF zero). With FINAL_SITE_SCALE the per-dimension scale
        is transported too:  h' = (1-a_f) h + a_f [(h - m_j) s_ref/s_j + m_ref].
        A cold entry has a = 0 and is the identity, exactly like the other
        sites; the statistics are recorded under the upstream corrections.
        """
        path = self.final_site_file or os.path.join(
            self.cfg.CKPT_DIR, "ln_stats", f"final_{self._backbone_key}.pt")
        if self.final_ref_mode == "zero":
            d = self.feat_dim or self.classifier_layer.in_features
            ref_mu, ref_sq = torch.zeros(d, device="cuda"), torch.ones(d, device="cuda")
            n_img = 0
        else:
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"FINAL_SITE needs clean reference moments at {path}; "
                    "run calibrate_final_site.py --backbone <wrn|resnext|vit>")
            blob = torch.load(path, map_location="cuda")
            ref_mu, ref_sq = blob["mu"].cuda().float(), blob["sq"].cuda().float()
            n_img = blob.get("n_images", 0)
        self._final_ref = (ref_mu, ref_sq)
        self._final_idx = len(self._deep_sites)
        self._deep_sites.append(int(ref_mu.numel()))
        self.classifier_layer.register_forward_pre_hook(self._final_site_hook(self._final_idx))
        self.logger.info(
            f"[ProtoNEO] final site: classifier input ({ref_mu.numel()} dims) cached as site "
            f"{self._final_idx}, ref={self.final_ref_mode} ({n_img} clean images), "
            f"weight={self.final_weight}, scale={self.final_scale}")

    def _final_site_hook(self, idx):
        def hook(_module, inputs):
            h = inputs[0]
            if self._deep_record is not None:
                self._deep_record[idx] = (h.mean(dim=0), h.pow(2).mean(dim=0))
            proto = self._deep_active
            if proto is None or proto.deep_mu is None:
                return None
            n_b = min(proto.deep_n, self._n_eff) if self.eff_count else proto.deep_n
            a = min(self.deep_max_weight, n_b / (n_b + self.deep_prior))
            a = min(1.0, self.final_weight * a)
            if self.fixed_strength >= 0.0:
                a = self.fixed_strength
            if a <= 0.0:
                return None
            m_j = h.mean(dim=0) if self.estimator == "batch" else proto.deep_mu[idx]
            m_ref, q_ref = self._final_ref
            self._shift_log[idx] = float((a * (m_j - m_ref)).norm() / (m_ref.norm() + 1e-12))
            if self.final_scale:
                v_j = torch.clamp(proto.deep_sq[idx] - m_j.pow(2), min=1e-5)
                v_ref = torch.clamp(q_ref - m_ref.pow(2), min=1e-5)
                ratio = torch.sqrt(v_ref / v_j)
                if self.phi_max > 0:   # same bound as the block-site transport: |log ratio| <= PHI_MAX
                    ratio = ratio.clamp(math.exp(-self.phi_max), math.exp(self.phi_max))
                mapped = (h - m_j) * ratio + m_ref
                h2 = (1 - a) * h + a * mapped
            else:
                h2 = h - a * (m_j - m_ref)
            return (h2,) + tuple(inputs[1:])
        return hook

    def _install_deep_ln_sites(self):
        """Deep cache for LayerNorm backbones (ViT, ConvNeXt, Swin).

        These carry no source running statistics, so there is nothing to
        blend toward. Instead we map the current domain's activation
        distribution onto the stream's own global distribution: the global
        running estimate plays the role the frozen source statistics play on
        a BatchNorm network. LayerNorm normalizes per token across channels,
        so a per-channel domain offset survives it untouched and is exactly
        what this removes.

        This matters because the whole BatchNorm-adaptation family --
        BN-adapt, Tent, CoTTA, RoTTA -- cannot run on these backbones at all.
        """
        self._deep_sites = []
        self._ln_mode = True
        self._ln_src = self._load_ln_source_stats()
        for module in self.model.modules():
            if isinstance(module, nn.LayerNorm) and len(module.normalized_shape) == 1:
                idx = len(self._deep_sites)
                module.register_forward_hook(self._deep_ln_hook(idx))
                self._deep_sites.append(module.normalized_shape[0])
        if self._deep_sites:
            self.logger.info(
                f"[ProtoNEO] deep cache over {len(self._deep_sites)} LayerNorm sites "
                f"({sum(self._deep_sites)} channels total)")
        return len(self._deep_sites)

    @staticmethod
    def _channel_dims(x, channels):
        """Reduction dims and broadcast shape for the channel axis."""
        if x.shape[-1] == channels:          # (B, N, C) -- ViT / Swin tokens
            return list(range(x.dim() - 1)), [1] * (x.dim() - 1) + [-1]
        if x.dim() > 1 and x.shape[1] == channels:   # (B, C, H, W) -- ConvNeXt
            return [0] + list(range(2, x.dim())), [1, -1] + [1] * (x.dim() - 2)
        return None, None

    def _deep_ln_hook(self, idx):
        def hook(_module, _inputs, out):
            dims, shape = self._channel_dims(out, self._deep_sites[idx])
            if dims is None:
                return out
            if self._deep_record is not None:
                self._deep_record[idx] = (out.mean(dim=dims), out.pow(2).mean(dim=dims))
            proto = self._deep_active
            if proto is None or proto.deep_mu is None:
                return out
            if self._ln_src is not None:
                ref_mu, ref_sq = self._ln_src[0][idx], self._ln_src[1][idx]
            elif self._ln_global_mu is not None:
                ref_mu, ref_sq = self._ln_global_mu[idx], self._ln_global_sq[idx]
            else:
                return out
            n_b = min(proto.deep_n, self._n_eff) if self.eff_count else proto.deep_n
            a = min(self.deep_max_weight, n_b / (n_b + self.deep_prior))
            mu_j, sq_j = self._applied_state(proto, idx)
            ref_var = torch.clamp(ref_sq - ref_mu.pow(2), min=1e-5)
            # Map domain j onto the reference, then lerp so a cold cache is
            # the identity. LN_MEAN_ONLY skips the variance rescale, which is
            # the riskier half of the map at a site the network re-normalizes
            # anyway.
            if self.ln_mean_only:
                mapped = out - mu_j.view(shape) + ref_mu.view(shape)
            else:
                var_j = torch.clamp(sq_j - mu_j.pow(2), min=1e-5)
                mapped = (out - mu_j.view(shape)) * torch.sqrt(
                    ref_var / var_j).view(shape) + ref_mu.view(shape)
            return (1 - a) * out + a * mapped
        return hook

    def _applied_state(self, proto, idx):
        """The (mu, sq) state a site applies for this entry.

        Hierarchical global+local cache (HIER_PRIOR = n_delta > 0): the entry's
        state is modelled as theta_j = theta_global + delta_j with a zero-mean
        prior on the residual, so the posterior-mean state is

            theta_hat_j = theta_global + w_j (theta_j - theta_global),
            w_j = n_own / (n_own + n_delta),

        where n_own counts the samples the entry itself has folded in (NOT a
        count inherited at spawn). A young entry therefore behaves like the
        stream-wide estimator and a mature one recovers its own residual.
        Both raw moments are shrunk the same way. With n_delta = 0 the entry's
        own state is returned untouched (the original method).
        """
        mu_j, sq_j = proto.deep_mu[idx], proto.deep_sq[idx]
        if self.hier_prior <= 0.0 or self._global_mu is None:
            return mu_j, sq_j
        w = proto.deep_own / (proto.deep_own + self.hier_prior)
        g_mu, g_sq = self._global_mu[idx], self._global_sq[idx]
        return g_mu + w * (mu_j - g_mu), g_sq + w * (sq_j - g_sq)

    def _blend_var(self, src_var, d_var, a):
        """Mix the cached variance with the source variance.

        The default is linear. A shift acts on a channel's scale
        multiplicatively, so a geometric mix (equivalently, linear in log
        variance) is the natural interpolation and is what a log-normal prior
        centred on the source gives; "std" is linear in the standard
        deviation, and "none" leaves the source scale untouched, which bounds
        what the second moment contributes.
        """
        if self.var_blend == "linear":
            return (1 - a) * src_var + a * d_var
        if self.var_blend == "geometric":
            return torch.exp((1 - a) * torch.log(src_var.clamp_min(1e-5))
                             + a * torch.log(d_var.clamp_min(1e-5)))
        if self.var_blend == "std":
            return ((1 - a) * src_var.clamp_min(1e-5).sqrt()
                    + a * d_var.clamp_min(1e-5).sqrt()).pow(2)
        if self.var_blend == "none":
            return src_var
        raise ValueError(f"unknown DEEP_VAR_BLEND: {self.var_blend}")

    def _log_scale_shift(self, src_var, d_var, eps):
        """phi = log sigma_t - log sigma_s, the log-scale shift coordinate.

        eps sits inside both logs so that at a = 1 the transport reproduces
        the target-statistic normalization 1/sqrt(v_t + eps) exactly. PHI_MAX
        > 0 clamps the coordinate, bounding the per-channel rescale to
        exp(+-a*PHI_MAX).
        """
        phi = 0.5 * (torch.log(d_var + eps) - torch.log(src_var + eps))
        if self.phi_max > 0:
            phi = phi.clamp(-self.phi_max, self.phi_max)
        return phi

    def _affine_moments(self, src_mean, src_var, d_mu, d_var, a, eps):
        """Effective BN moments of the affine transport (TRANSPORT = affine).

        The transport z' = m_t - a*(m_t - m_s) + exp(-a*phi)*(z - m_t) followed
        by the SOURCE normalization (z' - m_s)/sqrt(v_s + eps) is, per channel,
        the normalization (z - mu_eff)/sqrt(var_eff + eps) with
            sigma_eff = sqrt(v_s + eps) * exp(a*phi)         (log-linear in a)
            mu_eff    = m_t - (1 - a)*(m_t - m_s)*exp(a*phi),
        so it costs nothing beyond today's per-channel arithmetic. a = 0 is
        returned as the untouched source moments (bit-exact identity).
        """
        if a == 0:
            return src_mean, src_var
        g = torch.exp(a * self._log_scale_shift(src_var, d_var, eps))
        mu_eff = d_mu - (1 - a) * (d_mu - src_mean) * g
        var_eff = (src_var + eps) * g.pow(2) - eps
        return mu_eff, var_eff

    def _deep_forward(self, bn, idx):
        def forward(x):
            dims = [0] + list(range(2, x.dim()))
            shape = [1, -1] + [1] * (x.dim() - 2)
            proto = self._deep_active
            mean, var = bn.src_mean, bn.src_var
            if proto is not None and proto.deep_mu is not None:
                # Warm in by sample count, but cap how far the source
                # statistics are ever displaced. The cap is what matters:
                # without it the blend keeps drifting toward 1 as the stream
                # lengthens, so the effective correction depends on stream
                # length rather than on the domain.
                n_b = min(proto.deep_n, self._n_eff) if self.eff_count else proto.deep_n
                a = min(self.deep_max_weight, n_b / (n_b + self.deep_prior))
                if self.site_gates and idx < len(self._gate):
                    a = a * self._gate[idx]
                if self.fixed_strength >= 0.0:
                    a = self.fixed_strength
                if self.estimator == "batch":
                    d_mu = x.mean(dim=dims)
                    d_var = torch.clamp(x.pow(2).mean(dim=dims) - d_mu.pow(2), min=1e-5)
                else:
                    d_mu, d_sq = self._applied_state(proto, idx)
                    d_var = torch.clamp(d_sq - d_mu.pow(2), min=1e-5)
                self._shift_log[idx] = float((a * (d_mu - bn.src_mean)
                                              / torch.sqrt(bn.src_var + bn.eps)).norm()
                                             / d_mu.numel() ** 0.5)
                if self.transport == "affine":
                    mean, var = self._affine_moments(
                        bn.src_mean, bn.src_var, d_mu, d_var, a, bn.eps)
                else:
                    mean = (1 - a) * bn.src_mean + a * d_mu
                    var = self._blend_var(bn.src_var, d_var, a)
            if self._deep_record is not None:
                # First and second RAW moments. Averaging per-batch variances
                # would converge to the mean WITHIN-batch spread, which at
                # small batch is systematically below the population spread
                # no matter how many batches are averaged; raw moments give
                # var = E[x^2] - E[x]^2 correctly at any batch size.
                self._deep_record[idx] = (x.mean(dim=dims),
                                          x.pow(2).mean(dim=dims))
            x = (x - mean.view(shape)) / torch.sqrt(var.view(shape) + bn.eps)
            return x * bn.weight.view(shape) + bn.bias.view(shape)
        return forward

    def _update_ln_global(self, observed, batch):
        """Stream-wide reference the LayerNorm correction maps onto."""
        eta = 1.0 - (1.0 - self._current_rate()) ** batch
        if self._ln_global_mu is None:
            self._ln_global_mu = [m.clone() for m, _ in observed]
            self._ln_global_sq = [q.clone() for _, q in observed]
            self._ln_global_n = batch
            return
        self._ln_global_n += batch
        eta = max(eta, batch / self._ln_global_n)
        for i, (m, q) in enumerate(observed):
            self._ln_global_mu[i] = (1 - eta) * self._ln_global_mu[i] + eta * m
            self._ln_global_sq[i] = (1 - eta) * self._ln_global_sq[i] + eta * q

    def _effective_classes(self):
        """How many classes the stream actually exercises, estimated label-free.

        The perplexity exp(H) of the cumulative predicted-class marginal. Over a
        long stream the marginal approaches the task's class inventory, so this
        recovers ~10 on CIFAR-10 and ~100 on CIFAR-100 without ever seeing a
        label. It is deliberately cumulative: the short-window marginal used by
        the harm detector reflects the local correlated blob instead.
        """
        if self._cls_marg is None or self._cls_n < 1:
            return None
        q = self._cls_marg / self._cls_marg.sum().clamp_min(1e-8)
        h = float(-(q * torch.log(q + 1e-12)).sum())
        return math.exp(h)

    def _current_rate(self):
        """Per-sample EMA rate, either fixed or DERIVED from the stream.

        Sweeping eta over four cells x three seeds put every optimum in the
        interior, and crossing dataset x architecture showed the optimum tracks
        the TASK, not the backbone: identical across architectures within a
        dataset, 32x apart across datasets (CIFAR-10 5e-5, CIFAR-100 1.6e-3).
        Those land on eta = base * (C/10)^exp, and C is observable online -- so
        the rate can be read off the stream rather than tuned against labels.
        """
        if not self.auto_rate:
            return self.deep_momentum
        c = self._effective_classes()
        if c is None:
            return self.rate_min
        eta = self.rate_base * (max(c, 1.0) / 10.0) ** self.rate_exp
        return float(min(max(eta, self.rate_min), self.rate_max))

    def _deep_update(self, proto, observed, batch):
        """Fold this batch's site statistics into the prototype.

        Both the count and the EMA rate are in SAMPLES, not batches. With a
        per-batch rate the averaging window would be 1/eta batches, i.e. 128x
        fewer samples at B=1 than at B=128 -- which is what made the deep
        cache collapse at batch size one: the site statistics were estimated
        from ~20 images and the blend still trusted them.

        A stream-wide running estimate is kept alongside the per-domain ones so
        a newly spawned domain can start from "the average shift seen so far"
        instead of from the source model. On a single pass over many distinct
        domains every prototype is otherwise born cold and never warms up.
        """
        eta = 1.0 - (1.0 - self._current_rate()) ** batch
        # stream-wide estimate, updated regardless of which domain is active
        if self._global_mu is None:
            self._global_mu = [m.clone() for m, _ in observed]
            self._global_sq = [q.clone() for _, q in observed]
            self._global_n = batch
        else:
            self._global_n += batch
            g = max(eta, batch / self._global_n)
            for i, (m, q) in enumerate(observed):
                self._global_mu[i] = (1 - g) * self._global_mu[i] + g * m
                self._global_sq[i] = (1 - g) * self._global_sq[i] + g * q
        proto.deep_own += batch
        if proto.deep_mu is None:
            w = self.spawn_inherit
            if w > 0.0 and self._global_mu is not None:
                # blend the batch's own statistics toward the stream-wide prior,
                # and inherit a share of its count so the correction is live at once
                proto.deep_mu = [(1 - w) * m + w * gm
                                 for (m, _), gm in zip(observed, self._global_mu)]
                proto.deep_sq = [(1 - w) * q + w * gq
                                 for (_, q), gq in zip(observed, self._global_sq)]
                proto.deep_n = batch + w * self._global_n
            else:
                proto.deep_mu = [m.clone() for m, _ in observed]
                proto.deep_sq = [q.clone() for _, q in observed]
                proto.deep_n = batch
            return
        proto.deep_n += batch
        eta = max(eta, batch / proto.deep_n)
        for i, (m, q) in enumerate(observed):
            proto.deep_mu[i] = (1 - eta) * proto.deep_mu[i] + eta * m
            proto.deep_sq[i] = (1 - eta) * proto.deep_sq[i] + eta * q

    # ------------------------------------------------------------------ #
    # wavelet signature                                                  #
    # ------------------------------------------------------------------ #

    def _signature(self, x):
        if self.signature == "wavelet":
            return self._wavelet_signature(x)
        if self.signature == "chanstat":
            # Channel-wise mean/variance descriptor, as used to cluster
            # sample memories in prior PTTA work; included to isolate what
            # the frequency-domain signature contributes to retrieval.
            mu = x.mean(dim=[2, 3])
            var = x.var(dim=[2, 3], unbiased=False)
            return torch.cat([mu, torch.log(var + 1e-8)], dim=1)
        raise ValueError(f"unknown SIGNATURE: {self.signature}")

    @staticmethod
    def _wavelet_signature(x, levels=3, eps=1e-8):
        """3-level orthonormal Haar DWT stats of the grayscale image.

        Returns [B, 3*levels + 3]: per-level LH/HL/HH log-energies, plus
        final-LL mean (brightness), final-LL log-variance (coarse contrast)
        and global pixel log-variance.
        """
        g = x.mean(dim=1, keepdim=True)
        feats = []
        cur = g
        for _ in range(levels):
            a = cur[..., 0::2, 0::2]
            b = cur[..., 0::2, 1::2]
            c = cur[..., 1::2, 0::2]
            d = cur[..., 1::2, 1::2]
            ll = (a + b + c + d) / 2
            lh = (a - b + c - d) / 2
            hl = (a + b - c - d) / 2
            hh = (a - b - c + d) / 2
            for band in (lh, hl, hh):
                feats.append(torch.log(band.pow(2).mean(dim=[1, 2, 3]) + eps))
            cur = ll
        feats.append(cur.mean(dim=[1, 2, 3]))
        feats.append(torch.log(cur.var(dim=[1, 2, 3], unbiased=False) + eps))
        feats.append(torch.log(g.var(dim=[1, 2, 3], unbiased=False) + eps))
        return torch.stack(feats, dim=1)

    def _standardize(self, sig):
        var = torch.clamp(self.sig_m2 - self.sig_m.pow(2), min=1e-6)
        return (sig - self.sig_m) / torch.sqrt(var)

    def _sig_distance(self, a_raw, b_raw):
        d = self._standardize(a_raw) - self._standardize(b_raw)
        return d.norm() / math.sqrt(d.numel())

    # ------------------------------------------------------------------ #
    # prototype memory                                                   #
    # ------------------------------------------------------------------ #

    def _source_moments(self):
        """Per-site raw moments of the SOURCE initialisation (reset arm)."""
        if self._src_moments is not None:
            return self._src_moments
        out = []
        if self._vit_mode:
            for ref in self._vit_ref:
                out.append((ref.clone(), ref.pow(2).clone()))
        elif self._deep_mods:
            for bn in self._deep_mods:
                out.append((bn.src_mean.clone(),
                            (bn.src_var + bn.src_mean.pow(2)).clone()))
        else:
            return None
        if self.final_site and self._final_ref is not None:
            out.append((self._final_ref[0].clone(), self._final_ref[1].clone()))
        self._src_moments = out
        return out

    def log_entry_counts(self):
        """Per-entry observation counts -- what the blend schedule actually reads."""
        rows = [(i, int(p.deep_n), round(min(self.deep_max_weight,
                (min(p.deep_n, self._n_eff) if self.eff_count else p.deep_n)
                / ((min(p.deep_n, self._n_eff) if self.eff_count else p.deep_n)
                   + self.deep_prior)), 3))
                for i, p in enumerate(self.prototypes)]
        self.logger.info("[ProtoNEO] entry counts (idx, n, final a): " + str(rows))
        return rows

    def _spawn(self, query, dist=float("nan")):
        if len(self.prototypes) >= self.max_prototypes:
            scores = [
                (p.reliability if self.last_layer else 1.0)
                * math.exp(-(self.step - p.last_used) / self.recency_halflife)
                for p in self.prototypes
            ]
            evict = scores.index(min(scores))
            self.logger.info(
                f"[ProtoNEO] step {self.step}: evicting prototype {evict} "
                f"(r={self.prototypes[evict].reliability:.2f})")
            self.prototypes.pop(evict)
        # A fresh prototype's covariance prior is unit: signatures are
        # standardized, so unit variance IS the stream-wide spread, and its
        # acceptance region is sane before it has estimated one of its own.
        proto = _Prototype(query, self.num_class,
                           self.feat_dim if self.last_layer else None, query.device,
                           self.step, key_var=torch.ones_like(query))
        self.prototypes.append(proto)
        self.spawn_count += 1
        self.logger.info(
            f"[ProtoNEO] step {self.step}: spawned prototype at dist {dist:.2f} "
            f"({len(self.prototypes)}/{self.max_prototypes} in cache)")
        return proto

    def _route_distance(self, query, proto):
        """Distance from a query signature to a prototype.

        With ROUTE="maha" this is the mean per-dimension squared Mahalanobis
        distance under the prototype's own diagonal covariance, whose
        expectation is 1 for a batch genuinely from that domain -- so the
        spawn threshold means the same thing on every benchmark. With
        ROUTE="l2" it is the per-dimension RMS z-score used previously,
        which has to be recalibrated per dataset.
        """
        if self.route == "l2":
            return self._sig_distance(query, proto.key)
        d = self._standardize(query) - self._standardize(proto.key)
        return (d.pow(2) / self._key_var_eff(proto)).mean()

    def _key_var_eff(self, proto):
        """Prototype covariance shrunk toward the unit (global) prior.

        Signatures are standardized, so the stream-wide variance is 1 by
        construction and that is the right prior. Shrinkage is not optional:
        the key chases its own queries, so a young prototype sees near-zero
        deviations, its raw covariance collapses, and its acceptance region
        closes to a point -- which makes every subsequent batch look
        infinitely far away and spawns a new prototype every step. That
        thrashing is exactly what starved the deep cache at batch size one.
        """
        w = proto.key_n / (proto.key_n + self.key_var_prior)
        return w * proto.key_var + (1 - w) * torch.ones_like(proto.key_var) + 1e-6

    def _route_threshold(self):
        if self.tau_mode == "auto" and self._tau_auto is not None:
            return self._tau_auto
        return self.tau_maha if self.route == "maha" else self.tau_new

    def _tau_calibrate(self, d):
        """Label-free spawn-threshold calibration from the stream itself.

        The right threshold sits between the within-domain spread of the
        query-to-nearest-key distance and the between-domain jumps -- both
        observable online. Collect the first TAU_WARM distances, take a
        robust center and scale (median + k*MAD, immune to the few
        domain-change outliers in the window), and freeze
        tau = med + k*MAD. During calibration nothing spawns, so the
        distances measure drift around a single reference. The same rule
        yields ~1 on CIFAR corruption streams and ~0.3 on ImageNet-R,
        tracking the benchmark-dependent scale that a fixed threshold
        misses.
        """
        self._tau_obs.append(float(d))
        if len(self._tau_obs) >= self.tau_warm:
            t = torch.tensor(self._tau_obs)
            med = t.median()
            mad = (t - med).abs().median()
            self._tau_auto = float(med + self.tau_k * mad)
            self.logger.info(
                f"[ProtoNEO] auto tau_new = {self._tau_auto:.3f} "
                f"(median {float(med):.3f} + {self.tau_k} x MAD {float(mad):.3f}, "
                f"{len(self._tau_obs)} batches)")

    def _oracle_retrieve(self, query):
        """Route by the true domain id: one entry per domain, no key logic."""
        dom = self.oracle_domain
        if dom not in self._oracle_map:
            self._spawn(query)
            self._oracle_map[dom] = self.prototypes[-1]
        proto = self._oracle_map[dom]
        proto.last_used = self.step
        return proto

    def _retrieve(self, query, z_batch):
        if not self.prototypes:
            return self._spawn(query)
        dists = [self._route_distance(query, p) for p in self.prototypes]
        jmin = int(torch.stack(dists).argmin())
        if self.tau_mode == "auto" and self._tau_auto is None:
            self._tau_calibrate(dists[jmin])
            proto = self.prototypes[jmin]      # no spawning while calibrating
            proto.last_used = self.step
            return proto
        if dists[jmin] > self._route_threshold():
            return self._spawn(query, float(dists[jmin]))
        proto = self.prototypes[jmin]
        # Key updates are gated on the instantaneous batch signature: during a
        # domain transition incoming batches sit far from the key, so the key
        # stops chasing the drifting smoothed query and the distance can grow
        # enough to spawn a new prototype instead of dragging the old one
        # across domains.
        if self._route_distance(z_batch, proto) <= self._route_threshold():
            eta_k = max(self.key_momentum, 1.0 / (proto.key_n + 1))
            delta = self._standardize(z_batch) - self._standardize(proto.key)
            proto.key = (1 - eta_k) * proto.key + eta_k * z_batch
            # Track the spread of signatures that route here, so the domain
            # defines its own acceptance region.
            proto.key_var = (1 - eta_k) * proto.key_var + eta_k * delta.pow(2)
            proto.key_n += 1
        proto.last_used = self.step
        return proto

    def _near_negative(self, query):
        return any(self._sig_distance(query, neg) < self.tau_neg for neg in self.neg_cache)

    # ------------------------------------------------------------------ #
    # delta estimation                                                   #
    # ------------------------------------------------------------------ #

    def _sample_eta(self, batch, seen):
        """EMA rate for a batch of `batch` samples, given `seen` so far.

        FEAT_MOMENTUM is PER SAMPLE, so the averaging window is a fixed number
        of samples at any batch size. With a per-batch rate the window would
        shrink 128-fold at B=1, which made the global mean too noisy to
        correct with -- the same failure the deep cache hit.
        """
        eta = 1.0 - (1.0 - self.feat_momentum) ** batch
        return max(eta, batch / max(seen, batch))

    def _shrunk_mean(self, class_mean, update_count, mu_freq):
        """The scope's mean feature, interpolating balanced <-> frequency.

        SHRINK_PRIOR < 0 (the default) uses the frequency-weighted mean
        alone: it needs no pseudo-labels, and on class-balanced benchmarks
        it is the better estimator by a wide margin -- with true labels the
        balanced mean is the same vector, so estimating the labels can only
        lose (see the decomposition in ProtoNEO_Method.md).

        SHRINK_PRIOR >= 0 enables class balancing, which pays only when the
        stream's label shift outweighs pseudo-label contamination (large C).
        Each class then contributes alpha_c * m_c + (1 - alpha_c) * mu_freq
        with alpha_c = u_c/(u_c+u0), so thin classes fall back to the
        low-variance frequency mean; u0 = 0 is the pure balanced estimator.
        """
        if self.shrink_prior < 0:
            return mu_freq
        seen = update_count > 0
        if not bool(seen.any()):
            return mu_freq
        if self.shrink_prior <= 0:
            return class_mean[seen].mean(dim=0)
        # Average over classes with evidence only. Normalizing by the head's
        # class count instead would shrink the balanced term by the fraction
        # of classes the stream happens to contain -- a no-op when every
        # class appears (CIFAR), but a 5x under-correction on a 200-class
        # stream through a 1000-way head.
        alpha = (update_count[seen] / (update_count[seen] + self.shrink_prior)).unsqueeze(1)
        return (alpha * class_mean[seen]).mean(dim=0) + (1 - alpha.mean()) * mu_freq

    def _delta(self, proto):
        """Blend of the prototype's shrunk balanced mean and the global one (§2)."""
        if self.mode == "neo":
            return self.mu_neo
        mu_g = self._shrunk_mean(
            self.global_class_mean, self.global_update_count, self.mu_neo)
        if self.mode == "neo_balanced" or proto is None:
            return mu_g
        mu_freq_j = proto.mu_freq if proto.mu_freq is not None else self.mu_neo
        mu_j = self._shrunk_mean(proto.class_mean, proto.update_count, mu_freq_j)
        w = proto.reliability * proto.n_effective / (proto.n_effective + self.count_prior)
        return w * mu_j + (1 - w) * mu_g

    @staticmethod
    def _update_class_means(mean, count, update_count, feats, labels, momentum):
        # Count-adaptive momentum: behaves like a running average for the
        # first ~1/momentum updates of a class, then like an EMA that can
        # track drift. A fixed EMA would leave fresh means dominated by
        # their first batch for a long time.
        for c in labels.unique():
            ci = int(c)
            mask = labels == c
            fc = feats[mask].mean(dim=0)
            eta = max(momentum, 1.0 / (float(update_count[ci]) + 1.0))
            mean[ci] = (1 - eta) * mean[ci] + eta * fc
            count[ci] += int(mask.sum())
            update_count[ci] += 1

    # ------------------------------------------------------------------ #
    # forward                                                            #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def forward_and_adapt(self, batch_data, model, optimizer):
        model.eval()
        self.step += 1
        self.total_seen += batch_data.size(0)

        # --- signature bookkeeping (always on, also during warmup) -------- #
        # This happens BEFORE the forward pass: the signature depends only on
        # the raw image, so the prototype is known in time for the deep cache
        # to condition the forward pass itself, and one pass suffices.
        # EMA statistics initialize from the first batch: starting from zeros
        # would leave them badly biased for the first ~1/momentum batches.
        sig = self._signature(batch_data)
        z_batch = sig.mean(dim=0)
        if self.sig_m is None:
            self.sig_m = z_batch.clone()
            self.sig_m2 = sig.pow(2).mean(dim=0) + 1e-4
            self.sig_smooth = z_batch.clone()
        else:
            self.sig_m = (1 - self.sig_momentum) * self.sig_m + self.sig_momentum * z_batch
            self.sig_m2 = (1 - self.sig_momentum) * self.sig_m2 + self.sig_momentum * sig.pow(2).mean(dim=0)
            # SMOOTH_RHO is per-sample: a 128-sample batch mean is already a
            # good domain estimate (rho_eff ~ 0.3), a single sample is not
            # (rho_eff ~ 0.99), so the query granularity adapts to batch size.
            rho_eff = self.smooth_rho ** batch_data.size(0)
            self.sig_smooth = rho_eff * self.sig_smooth + (1 - rho_eff) * z_batch
        query = self.sig_smooth

        # --- route, then run the (conditioned) forward pass --------------- #
        warm = self.total_seen >= self.warmup_samples
        blocked = self._near_negative(query) if self.neg_cache else False
        proto = None
        if warm and not blocked and self.mode == "proto":
            if self.oracle_domain is not None:
                proto = self._oracle_retrieve(query)
            else:
                proto = self._retrieve(query, z_batch)
        prev_entry = self.last_entry
        self.last_entry = -1 if proto is None else next(
            i for i, p in enumerate(self.prototypes) if p is proto)
        if (self.reset_on_revisit and proto is not None
                and proto.deep_mu is not None and self.last_entry != prev_entry):
            # Recurrence control: this entry is being returned to after a gap.
            # Drop what it remembers, keep what drives its strength, so the two
            # arms differ only in the retained statistics.
            src = self._source_moments()
            if src is not None:
                proto.deep_mu = [m.clone() for m, _q in src]
                proto.deep_sq = [q.clone() for _m, q in src]

        # Site statistics need enough samples per step to be estimable; below
        # that the deep correction is skipped entirely and the method falls
        # back to the last-layer correction, which is well behaved at B=1.
        deep_ok = (self.deep or self.final_site) and batch_data.size(0) >= self.deep_min_batch
        deep_scope = proto if deep_ok else None
        if deep_ok and self.mode != "proto" and warm and not blocked:
            if self._global_proto is None:
                self._global_proto = _Prototype(
                    query, self.num_class,
                    (self.feat_dim or 1) if self.last_layer else None, query.device, self.step)
            deep_scope = self._global_proto
        self._deep_active = deep_scope if deep_ok else None
        self._deep_record = {} if (deep_ok and (deep_scope is not None
                            or self._ln_mode or self._vit_mode)) else None
        logits_raw = model(batch_data)
        h = self._holder.pop("feat")
        if self._deep_record:
            observed = [self._deep_record[i] for i in range(len(self._deep_sites))
                        if i in self._deep_record]
            if len(observed) == len(self._deep_sites):
                if self._ln_mode or (self._vit_mode and self._vit_ref is None):
                    self._update_ln_global(observed, batch_data.size(0))
                if deep_scope is not None:
                    self._deep_update(deep_scope, observed, batch_data.size(0))
        self._deep_active = self._deep_record = None

        if not self.last_layer:
            # Deep-only method: the conditioned forward pass IS the output
            # (same numerics as the general path: log of the clamped softmax).
            if self.lame_post:
                return torch.log(_neo_lame(torch.softmax(logits_raw, dim=1), h) + 1e-12)
            return torch.log(torch.softmax(logits_raw, dim=1) + 1e-12)

        if self.global_class_mean is None:
            self._lazy_init(h)

        p_raw = torch.softmax(logits_raw, dim=1)
        entropy_raw = torch.sum(-p_raw * torch.log(p_raw + 1e-6), dim=1)
        top2 = torch.topk(p_raw, k=2, dim=1).values
        margin = top2[:, 0] - top2[:, 1]
        label_raw = torch.argmax(p_raw, dim=1)

        # NEO's ungated frequency-weighted mean (the mode-"neo" statistic),
        # with count-adaptive momentum (running average early, EMA later).
        if self.mu_neo is None:
            self.mu_neo = h.mean(dim=0)
        else:
            eta = self._sample_eta(batch_data.size(0), self.total_seen)
            self.mu_neo = (1 - eta) * self.mu_neo + eta * h.mean(dim=0)
        # --- last-layer correction on top of the (possibly deep-corrected)
        # features. With the deep cache on, most of the shift is already gone
        # and this term shrinks toward zero on its own.
        delta = None
        if warm and not blocked:
            if proto is not None:
                # Per-prototype frequency mean (shrink target): ungated,
                # label-free, count-adaptive like every other mean here.
                proto.freq_updates += batch_data.size(0)
                eta = self._sample_eta(batch_data.size(0), proto.freq_updates)
                bm = h.mean(dim=0)
                proto.mu_freq = bm if proto.mu_freq is None \
                    else (1 - eta) * proto.mu_freq + eta * bm
            delta = self._delta(proto)

        # --- correct + fuse ----------------------------------------------- #
        if delta is None:
            p_neo = p_raw
            fused = p_raw
            corrected = False
        else:
            logit_shift = torch.mv(self.classifier_layer.weight, delta)
            logits_neo = logits_raw - logit_shift.unsqueeze(0)
            p_neo = torch.softmax(logits_neo, dim=1)
            if self.lambda_fixed >= 0:
                lam = torch.full_like(entropy_raw, self.lambda_fixed)
            else:
                # Ablation-only rule from draft v1. Empirically counter-
                # productive: re-centering removes a confident logit bias, so
                # good corrections RAISE per-sample entropy and this rule
                # suppresses them exactly when they work.
                entropy_neo = torch.sum(-p_neo * torch.log(p_neo + 1e-6), dim=1)
                lam = torch.sigmoid((entropy_neo - entropy_raw) / self.fusion_temp)
                lam = torch.clamp(lam, self.lambda_min, self.lambda_max)
            fused = lam.unsqueeze(1) * p_raw + (1 - lam.unsqueeze(1)) * p_neo
            corrected = True

            # Label-free health signal for a bias-removal correction: the
            # marginal prediction should get MORE uniform. A drop in marginal
            # entropy means the correction is collapsing predictions toward a
            # class — the actual harm mode.
            #
            # The marginal is tracked as a per-sample EMA rather than read off
            # the current batch: at batch size 1 a batch marginal degenerates
            # into a per-sample entropy, whose noise trips the harm detector
            # and permanently disables adaptation through the negative cache.
            # cumulative predicted-class marginal, for the derived rate
            hard = torch.zeros_like(p_raw).scatter_(1, p_raw.argmax(1, keepdim=True), 1.0)
            hb, nb = hard.sum(dim=0), hard.size(0)
            if self._cls_marg is None:
                self._cls_marg, self._cls_n = hb, nb
            else:
                self._cls_marg = self._cls_marg + hb
                self._cls_n += nb
            if self.auto_rate and self.step % 200 == 0:
                c = self._effective_classes()
                self.logger.info(f"[ProtoNEO] step {self.step}: C_eff={c:.1f} "
                                 f"-> eta={self._current_rate():.2e}")
            rho_m = self.marginal_rho ** batch_data.size(0)
            if self.pbar_raw is None:
                self.pbar_raw, self.pbar_neo = p_raw.mean(dim=0), p_neo.mean(dim=0)
            else:
                self.pbar_raw = rho_m * self.pbar_raw + (1 - rho_m) * p_raw.mean(dim=0)
                self.pbar_neo = rho_m * self.pbar_neo + (1 - rho_m) * p_neo.mean(dim=0)
            hm_raw = float(torch.sum(-self.pbar_raw * torch.log(self.pbar_raw + 1e-6)))
            hm_neo = float(torch.sum(-self.pbar_neo * torch.log(self.pbar_neo + 1e-6)))
            balance_gain = hm_neo - hm_raw
            if proto is not None:
                helped = torch.sigmoid(torch.tensor(balance_gain / 0.1)).item()
                proto.reliability = (1 - self.rel_momentum) * proto.reliability \
                    + self.rel_momentum * helped
            if balance_gain < -self.neg_margin:
                self.neg_cache.append(query.clone())

        # --- statistics update (§5) ---------------------------------------- #
        # Pseudo-labels come from the frozen raw path (argmax of p_raw), and
        # means are computed over raw features, so the delta estimator is
        # feedback-free by construction: no corrected quantity ever enters
        # its own statistics. Label errors only blur the class BALANCE, so
        # estimation is ungated by default (CONF_MARGIN 0); a margin gate
        # remains available but biases delta toward easy samples.
        gate = margin > self.conf_margin
        n_gated = int(gate.sum())
        if n_gated > 0:
            hg, lg = h[gate], label_raw[gate]
            self._update_class_means(
                self.global_class_mean, self.global_class_count,
                self.global_update_count, hg, lg, self.feat_momentum)
            self.gated_seen += n_gated
            if proto is not None:
                self._update_class_means(
                    proto.class_mean, proto.class_count,
                    proto.update_count, hg, lg, self.feat_momentum)
                proto.n_effective += n_gated
                batch_hist = torch.bincount(lg, minlength=self.num_class).float()
                proto.hist = 0.95 * proto.hist + 0.05 * batch_hist / batch_hist.sum()

        # Optional cached-prior fusion — OFF by default, ablation only (§6).
        if self.gamma > 0 and corrected and proto is not None and proto.hist.sum() > 0:
            q = proto.hist / proto.hist.sum()
            fused = (1 - self.gamma) * fused + self.gamma * q.unsqueeze(0)

        # Optional composition with within-batch label propagation. The two
        # corrections act in different spaces -- we move the feature, LAME
        # reshapes the output distribution over a batch neighbourhood graph --
        # so they can be stacked. Off by default (LAME_KNN = 0).
        if self.lame_knn > 0 and batch_data.size(0) > self.lame_knn:
            fused = self._lame_refine(fused, h)
        if self.lame_post:
            fused = _neo_lame(fused, h)

        return torch.log(fused + 1e-12)

    def _lame_refine(self, probs, h):
        """Laplacian-adjusted refinement of `probs` over a kNN graph on h."""
        f = torch.nn.functional.normalize(h, dim=1)
        sim = f @ f.t()
        sim.fill_diagonal_(-1.0)
        vals, idx = torch.topk(sim, k=self.lame_knn, dim=1)
        W = torch.zeros_like(sim)
        W.scatter_(1, idx, vals.clamp(min=0))
        W = (W + W.t()) / 2
        unary = torch.log(probs + 1e-12)
        z = probs
        for _ in range(20):
            z_new = torch.softmax(unary + W @ z, dim=1)
            if float((z_new - z).abs().max()) < 1e-6:
                return z_new
            z = z_new
        return z

    def _lazy_init(self, h):
        self.feat_dim = h.size(1)
        device = h.device
        self.global_class_mean = torch.zeros(self.num_class, self.feat_dim, device=device)
        self.global_class_count = torch.zeros(self.num_class, device=device)
        self.global_update_count = torch.zeros(self.num_class, device=device)


@torch.no_grad()
def _neo_lame(probas, feats, knn=5, bound_lambda=1.0, max_steps=100):
    """LAME exactly as in the NEO repository's tta_library/lame.py (kNN affinity, k=5, force_symmetry=True),
    applied to StreamNorm's output probabilities and corrected classifier input."""
    unary = -torch.log(probas + 1e-10)
    X = torch.nn.functional.normalize(feats, p=2, dim=-1)
    N = X.size(0)
    dist = torch.norm(X.unsqueeze(0) - X.unsqueeze(1), dim=-1, p=2)
    knn_index = dist.topk(min(knn + 1, N), -1, largest=False).indices[:, 1:]
    W = torch.zeros(N, N, device=X.device)
    W.scatter_(dim=-1, index=knn_index, value=1.0)
    kernel = 0.5 * (W + W.t())
    old_e = float("inf")
    Y = (-unary).softmax(-1)
    for i in range(max_steps):
        pairwise = bound_lambda * kernel.matmul(Y)
        Y = (-unary + pairwise).softmax(-1)
        e = (unary * Y - bound_lambda * pairwise * Y + Y * torch.log(Y.clip(1e-20))).sum().item()
        if i > 1 and abs(e - old_e) <= 1e-8 * abs(old_e):
            break
        old_e = e
    return Y


def _transformer_blocks(model):
    """Residual blocks in forward order: ViT/DeiT/CLIP `.blocks`, or the flattened stage blocks of a
    hierarchical model (Swin `.layers[i].blocks`, whose outputs are (B, H, W, C) maps). None otherwise."""
    if hasattr(model, "blocks"):
        return list(model.blocks)
    if hasattr(model, "layers") and all(hasattr(l, "blocks") for l in model.layers):
        return [b for l in model.layers for b in l.blocks]
    return None
