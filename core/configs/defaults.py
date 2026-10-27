from yacs.config import CfgNode as CN


_C = CN()
cfg = _C


# ----------------------------- Model options ------------------------------- #
_C.MODEL = CN()

_C.MODEL.ARCH = 'Standard'

_C.MODEL.EPISODIC = False

_C.MODEL.PROJECTION = CN()

_C.MODEL.PROJECTION.HEAD = "linear"
_C.MODEL.PROJECTION.EMB_DIM = 2048
_C.MODEL.PROJECTION.FEA_DIM = 128

# ----------------------------- Corruption options -------------------------- #
_C.CORRUPTION = CN()

_C.CORRUPTION.DATASET = 'cifar10'
_C.CORRUPTION.SOURCE = ''
_C.CORRUPTION.TYPE = ['gaussian_noise', 'shot_noise', 'impulse_noise',
                      'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
                      'snow', 'frost', 'fog', 'brightness', 'contrast',
                      'elastic_transform', 'pixelate', 'jpeg_compression']
_C.CORRUPTION.SEVERITY = [5, 4, 3, 2, 1]
_C.CORRUPTION.NUM_EX = 10000
_C.CORRUPTION.FRESH_VISITS = False  # a domain listed k times uses k DISJOINT image slices, one per visit
_C.CORRUPTION.MIXED_SEVERITY = False  # each image at one severity in 1..5 (fixed per-image draw); needs all severities on disk
_C.CORRUPTION.MANIFEST = ""  # dataset "manifest": ordered stream file (CCC prefix)
_C.CORRUPTION.NUM_CLASS = -1

# ----------------------------- Input options -------------------------- #
_C.INPUT = CN()

_C.INPUT.SIZE = (32, 32)
_C.INPUT.INTERPOLATION = "bilinear"
_C.INPUT.PIXEL_MEAN = [0.485, 0.456, 0.406]
_C.INPUT.PIXEL_STD = [0.229, 0.224, 0.225]
_C.INPUT.TRANSFORMS = ("normalize", )

# ----------------------------- loader options -------------------------- #
_C.LOADER = CN()

_C.LOADER.SAMPLER = CN()
_C.LOADER.SAMPLER.TYPE = "sequence"
_C.LOADER.SAMPLER.GAMMA = 0.1
_C.LOADER.SAMPLER.EP_CLASSES = 100   # "episodes": classes per episode
_C.LOADER.SAMPLER.EP_LEN = 5120       # "episodes": images per episode (multiple of the batch size)
_C.LOADER.SAMPLER.EP_TOTAL = 204800   # "episodes": stream length (multiple of EP_LEN)
_C.LOADER.SAMPLER.SLOTS = 0  # 0 = legacy rule (num_class, capped at 100). Set explicitly on
#                              large label spaces: the slot count, not gamma, is what fixes how
#                              correlated the stream actually is (see ttasampler.py).

_C.LOADER.NUM_WORKS = 2


# ------------------------------- Batch norm options ------------------------ #
_C.BN = CN()
_C.BN.EPS = 1e-5
_C.BN.MOM = 0.1

# ------------------------------- Optimizer options ------------------------- #
_C.OPTIM = CN()
_C.OPTIM.STEPS = 1
_C.OPTIM.LR = 1e-3

_C.OPTIM.METHOD = 'Adam'
_C.OPTIM.BETA = 0.9
_C.OPTIM.MOMENTUM = 0.9
_C.OPTIM.DAMPENING = 0.0
_C.OPTIM.NESTEROV = True
_C.OPTIM.WD = 0.0

# ------------------------------- Testing options --------------------------- #
_C.TEST = CN()
_C.TEST.BATCH_SIZE = 64

# --------------------------------- CUDNN options --------------------------- #
_C.CUDNN = CN()
_C.CUDNN.BENCHMARK = True

# ---------------------------------- Misc options --------------------------- #

_C.DESC = ""
_C.SEED = -1
_C.OUTPUT_DIR = "./output"
_C.DATA_DIR = "./datasets"
_C.CKPT_DIR = "./ckpt"
_C.LOG_DEST = "log.txt"

_C.LOG_TIME = ''
_C.DEBUG = 0

# tta method specific
_C.ADAPTER = CN()

_C.ADAPTER.NAME = "rotta"

_C.ADAPTER.RoTTA = CN()
_C.ADAPTER.RoTTA.MEMORY_SIZE = 64
_C.ADAPTER.RoTTA.UPDATE_FREQUENCY = 64
_C.ADAPTER.RoTTA.NU = 0.001
_C.ADAPTER.RoTTA.ALPHA = 0.05
_C.ADAPTER.RoTTA.LAMBDA_T = 1.0
_C.ADAPTER.RoTTA.LAMBDA_U = 1.0


# ProtoNEO forward-only adapter (see ProtoNEO_Method.md)
_C.ADAPTER.PROTONEO = CN()
_C.ADAPTER.PROTONEO.MODE = "proto"  # proto = per-domain cache (default) | neo = single global
_C.ADAPTER.PROTONEO.NUM_PROTOTYPES = 16  # K, bounded domain cache size
_C.ADAPTER.PROTONEO.FEAT_MOMENTUM = 0.0004  # PER-SAMPLE feature-mean EMA (~0.05 at B=128)
_C.ADAPTER.PROTONEO.KEY_MOMENTUM = 0.05  # eta_k, prototype key EMA (gated)
_C.ADAPTER.PROTONEO.SMOOTH_RHO = 0.99  # per-sample rho; rho_eff = rho**batch_size
_C.ADAPTER.PROTONEO.DEEP = True  # cache per-domain stats at every BatchNorm site
_C.ADAPTER.PROTONEO.DEEP_PRIOR = 16384.0  # n0: slow warm-in -- early site statistics are
#                                          unreliable, and applying them at full strength
#                                          corrupts the fixed point (64.1 vs 61.5 on CIFAR-10)
_C.ADAPTER.PROTONEO.DEEP_MAX_WEIGHT = 0.9  # cap on how far domain stats displace source stats
_C.ADAPTER.PROTONEO.DEEP_MOMENTUM = 0.0002  # per-sample EMA rate. Swept 0..1.6e-3 x 4 CIFAR cells x 3 seeds:
#                                        every cell has an INTERIOR optimum, but they sit 8x apart (CIFAR-10
#                                        peaks at 1e-4, CIFAR-100 at 8e-4). 2e-4 is the best single value --
#                                        mean loss 0.83, worst-case 1.04, vs 2.34/5.80 for a cumulative average.
_C.ADAPTER.PROTONEO.AUTO_RATE = False  # derive DEEP_MOMENTUM from the stream instead of fixing it.
#                                        The rate optimum tracks the TASK (identical across architectures
#                                        within a dataset, 32x apart across datasets), and the task's class
#                                        inventory is observable label-free as the perplexity of the
#                                        cumulative predicted-class marginal -- so eta need not be tuned.
_C.ADAPTER.PROTONEO.RATE_BASE = 0.00005  # eta at C=10 classes (CIFAR-10 optimum)
_C.ADAPTER.PROTONEO.RATE_EXP = 1.5       # eta = RATE_BASE * (C/10)**RATE_EXP; C=100 -> 1.6e-3
_C.ADAPTER.PROTONEO.RATE_MIN = 0.00002
_C.ADAPTER.PROTONEO.RATE_MAX = 0.01
_C.ADAPTER.PROTONEO.LN_MEAN_ONLY = False  # LayerNorm: skip the variance rescale
_C.ADAPTER.PROTONEO.SITE_FILE = ""  # calibrated site selection (calibrate_sites.py); overrides VIT_BLOCKS / gates BN sites
_C.ADAPTER.PROTONEO.SPAWN_INHERIT = 0.0  # 0 = a new domain starts from the SOURCE model (original
#                                          behaviour); >0 warm-starts it from the stream-wide running
#                                          estimate, inheriting that share of its sample count. Single-pass
#                                          streams pay a cold start on every one of 15 domains and never
#                                          warm up, which is why we trail on std but lead on rec4x5.
_C.ADAPTER.PROTONEO.HIER_PRIOR = 0.0  # n_delta of the hierarchical global+local cache (0 = off).
#                                          The state a domain entry APPLIES is theta_global + w (theta_j -
#                                          theta_global) with w = n_own/(n_own + n_delta), n_own the samples the
#                                          entry itself has folded in: a young entry behaves like the stream-wide
#                                          estimator, a mature one recovers its own residual. Applies to both raw
#                                          moments on BN sites and to the per-position mean on ViT blocks.
_C.ADAPTER.PROTONEO.VIT_LAMBDA = 0.25  # multiplier on the INTERMEDIATE ViT block correction only.
#   With the final feature site active, a mean correction there already removes any common displacement the
#   intermediate sites introduce, so what survives is how they move examples relative to one another. This
#   knob measures that incremental value: lambda 0 = final-only, 1 = the current method.
_C.ADAPTER.PROTONEO.EFF_COUNT = False  # Cap the count that drives the blend at the EMA's effective
#   sample size N_eff = (2-eta)/eta. With a per-sample rate the estimator has FINITE memory (about 10,000
#   samples at eta=2e-4), but n counts an entry's whole lifetime, so on a 50,000-image domain the blend
#   reaches 0.75-0.9 while the estimate behind it is still worth ~10,000 samples. Capping n at N_eff makes
#   the strength schedule agree with the estimator's memory instead of with its exposure.
_C.ADAPTER.PROTONEO.RESET_ON_REVISIT = False  # Control for the recurrence claim: when an entry is
#   retrieved after a gap (it was not the active entry on the previous batch), reset its cached moments to
#   their SOURCE initialisation while PRESERVING its counters, so the correction strength schedule and the
#   routing are identical to the retained arm and only the retained statistics differ.
_C.ADAPTER.PROTONEO.SITE_GATES = ""  # "" hard H_l | "soft" v_l | "restricted" H_l*v_l  # Soft site gates instead of a hard keep/drop. The probe file
#   stores, per site, the fraction of independent calibration draws in which its net score was positive;
#   with gates on, a site is installed whenever that fraction is non-zero and its correction is scaled by
#   it, so a site all draws agree on acts at full strength and a marginal one acts weakly. This targets
#   the probe's sensitivity to the calibration draw, which is the largest remaining source of variance.
_C.ADAPTER.PROTONEO.ESTIMATOR = "history"  # mechanism ablation: "history" = cached running moments (the method);
#   "batch" = the CURRENT batch's own moments at the same sites (BN-adapt-style estimation), same correction rule
_C.ADAPTER.PROTONEO.FIXED_STRENGTH = -1.0  # mechanism ablation: >= 0 replaces the count-based blend with this
#   constant strength at every site (after the common warm-up), so estimators are compared at matched strength
_C.ADAPTER.PROTONEO.VIT_STAT = "pos"  # pos (method) | pooled+cls | pooled: reduction axes of ViT block statistics
_C.ADAPTER.PROTONEO.SITE_RULE = "probe"  # "probe": the blob-control pooled-family probe file for this backbone
#                                     (sites_<backbone>_blob.pt) -- the final method's rule; "last_third": the
#                                     last third of candidate sites (BN sites on CNNs, blocks on ViT)
_C.ADAPTER.PROTONEO.SITE_FAMILY = "all"  # which probe family's site set to use from SITE_FILE:
#                                          pixel (noise/blur-like shifts) | style (posterize/sketch-like) | all.
#                                          They disagree on ViT -- corruption needs early+mid blocks, rendition
#                                          only late ones -- so the family must match the shift being faced.
_C.ADAPTER.PROTONEO.VIT_BLOCKS = [8, 9, 10, 11]  # late-block cache sites (oracle: early blocks harmful)
_C.ADAPTER.PROTONEO.VIT_REF_FILE = ""  # block reference file override ("" = ckpt/ln_stats/<ARCH>_blocks.pt)
_C.ADAPTER.PROTONEO.VIT_VARIANT = "pos"  # pos (per-position mean) | raw (per-channel)
_C.ADAPTER.PROTONEO.VIT_REF_DEGRADE = 0  # match reference preprocessing (64 for upsampled benchmarks)
_C.ADAPTER.PROTONEO.DEEP_MIN_BATCH = 1  # deep correction is batch-size invariant, so always on
_C.ADAPTER.PROTONEO.DEEP_BATCH_PRIOR = 0.0  # deprecated; per-sample EMA rates made this unnecessary
_C.ADAPTER.PROTONEO.ROUTE = "l2"  # l2 | maha (per-domain diagonal covariance)
_C.ADAPTER.PROTONEO.KEY_VAR_PRIOR = 32.0  # shrink prototype covariance toward the unit prior
_C.ADAPTER.PROTONEO.TAU_MAHA = 3.0  # spawn threshold for maha routing (E[d]=1 in-domain)
_C.ADAPTER.PROTONEO.LAME_KNN = 0  # >0 composes within-batch label propagation on top
_C.ADAPTER.PROTONEO.LAME_POST = False  # apply LAME (NEO-repository algorithm) to the corrected classifier input
_C.ADAPTER.PROTONEO.SIGNATURE = "wavelet"  # wavelet | chanstat (channel mean/var descriptor)
_C.ADAPTER.PROTONEO.SIG_MOMENTUM = 0.05  # signature standardization stats EMA
_C.ADAPTER.PROTONEO.TAU_MODE = "fixed"  # fixed: use TAU_NEW | auto: calibrate label-free from the
#                                          stream (median + TAU_K x MAD of the first TAU_WARM
#                                          query-to-nearest-key distances; no spawning meanwhile)
_C.ADAPTER.PROTONEO.TAU_K = 4.0
_C.ADAPTER.PROTONEO.DEEP_VAR_BLEND = "linear"  # linear | geometric | std | none: how the cached
#   variance is mixed with the source variance. A domain acts multiplicatively on a channel's scale,
#   so a geometric mix is the natural one; "none" bounds what the second moment is worth at all.
_C.ADAPTER.PROTONEO.TRANSPORT = "linear"  # linear (today: blend source/domain moments, DEEP_VAR_BLEND rule)
#   | affine: shift coordinates theta = m_t - m_s, phi = log sigma_t - log sigma_s and the transport
#   z' = m_t - a*theta + exp(-a*phi)*(z - m_t) applied before the SOURCE normalization: identity at a = 0,
#   exact moment matching at a = 1, scale interpolated in the log domain. DEEP_VAR_BLEND is then unused.
_C.ADAPTER.PROTONEO.VIT_SCALE = False  # ViT: also transport the per-position/channel SCALE with the same
#   log-scale rule (today: mean only). Needs the reference second moment: calibrate_vit_blocks.py --out
#   ckpt/ln_stats/<arch>_blocks_sq.pt (the mean-only reference file is left untouched).
_C.ADAPTER.PROTONEO.PHI_MAX = 0.0  # clamp on |phi| = |log sigma_t - log sigma_s| for the affine / VIT_SCALE
#   transports, i.e. the per-channel rescale is bounded to exp(+-a*PHI_MAX); 0 = no clamp.
_C.ADAPTER.PROTONEO.ORACLE_ROUTE = False  # diagnostic: route by the true domain id instead of the signature
_C.ADAPTER.PROTONEO.TAU_WARM = 100
_C.ADAPTER.PROTONEO.TAU_NEW = 1.0  # spawn threshold (per-dim RMS z-score)
_C.ADAPTER.PROTONEO.WARMUP_SAMPLES = 256  # N_warm before correction is applied
_C.ADAPTER.PROTONEO.COUNT_PRIOR = 128  # n_0 in the prototype/global blend weight
_C.ADAPTER.PROTONEO.CONF_MARGIN = 0.0  # optional margin gate on estimation (0 = ungated)
_C.ADAPTER.PROTONEO.SHRINK_PRIOR = -1.0  # <0: frequency mean (default, label-free). >=0: enable class
#                                          balancing with prior u0 (0 = pure balanced); worth it only at large NUM_CLASS
_C.ADAPTER.PROTONEO.FUSION_TEMP = 0.1  # T in the entropy-comparison lambda
_C.ADAPTER.PROTONEO.LAMBDA_MIN = 0.1  # floor on the raw-prediction weight
_C.ADAPTER.PROTONEO.LAMBDA_MAX = 0.9  # ceiling on the raw-prediction weight
_C.ADAPTER.PROTONEO.LAMBDA_FIXED = 1.0  # 1.0 = no last-layer re-centering term (final method; the deep
#                                        cache alone). 0.0 re-enables the term (appendix ablation only)
_C.ADAPTER.PROTONEO.GAMMA = 0.0  # cached class-prior fusion, ablation only
# H6: the classifier INPUT (penultimate / CLS feature) as one more cached site. Unlike the deleted
# last-layer term above (a logit shift toward a ZERO mean at full strength), this is a feature-space
# correction against a clean-SOURCE reference (calibrate_final_site.py -> ckpt/ln_stats/final_<backbone>.pt),
# warmed in and capped by the same blend a as every other site:  h' = h - min(1, w a) (m_j - m_ref).
_C.ADAPTER.PROTONEO.FINAL_SITE = True   # cache the classifier-input feature as one more site
_C.ADAPTER.PROTONEO.FINAL_SITE_WEIGHT = 8.0  # per-site gate w on the blend (effective weight min(1, w*a))
_C.ADAPTER.PROTONEO.FINAL_SITE_SCALE = False  # also transport the per-dimension scale onto the reference
_C.ADAPTER.PROTONEO.FINAL_SITE_REF = "source"  # source: clean-image moments | zero: re-center at 0 (NEO-like)
_C.ADAPTER.PROTONEO.FINAL_SITE_FILE = ""  # reference file; "" = <CKPT_DIR>/ln_stats/final_<backbone>.pt
_C.ADAPTER.PROTONEO.NEG_CACHE_SIZE = 32  # negative signature ring buffer
_C.ADAPTER.PROTONEO.NEG_MARGIN = 0.3  # marginal-entropy DROP that stores a negative
_C.ADAPTER.PROTONEO.TAU_NEG = 0.5  # distance under which a negative disables adaptation
_C.ADAPTER.PROTONEO.RELIABILITY_MOMENTUM = 0.1  # r_j EMA
_C.ADAPTER.PROTONEO.MARGINAL_RHO = 0.99  # per-sample EMA of the marginal prediction (rho**B)
_C.ADAPTER.PROTONEO.RECENCY_HALFLIFE = 500.0  # eviction recency decay (steps)


# Forward-only baselines
_C.ADAPTER.T3A = CN()
_C.ADAPTER.T3A.FILTER_K = 20  # M lowest-entropy supports per class
_C.ADAPTER.LAME = CN()
_C.ADAPTER.LAME.KNN = 5  # kNN affinity size
_C.ADAPTER.LAME.MAX_ITERS = 100  # fixed-point iterations
_C.ADAPTER.TENT = CN()
_C.ADAPTER.TENT.STEPS = 1
_C.ADAPTER.DUA = CN()
_C.ADAPTER.DUA.RHO0 = 0.1     # initial momentum (official)
_C.ADAPTER.DUA.OMEGA = 0.94   # per-step decay (official)
_C.ADAPTER.DUA.RHO_MIN = 0.005

_C.ADAPTER.TTN = CN()
_C.ADAPTER.TTN.SENS_FILE = ""   # per-layer shift-sensitivity scores (calibrate_sites.py --criterion shiftmag)
_C.ADAPTER.TTN.SCALE = 1.0      # global scale on alpha, swept so TTN is judged at its own best
_C.ADAPTER.TTN.A_MAX = 1.0

_C.ADAPTER.NOTE = CN()
_C.ADAPTER.NOTE.IABN_K = 4.0       # official CIFAR setting
_C.ADAPTER.NOTE.BN_MOMENTUM = 0.01
_C.ADAPTER.NOTE.MEMORY_SIZE = 64
_C.ADAPTER.NOTE.UPDATE_EVERY = 64
_C.ADAPTER.NOTE.TEMPERATURE = 1.0
_C.ADAPTER.NOTE.SKIP_THRES = 1

_C.ADAPTER.BNADAPT = CN()
_C.ADAPTER.BNADAPT.PRIOR = 16.0  # source-sample-equivalent weight N (0 = batch stats only)


# --------------------------------- Default config -------------------------- #
_CFG_DEFAULT = _C.clone()
_CFG_DEFAULT.freeze()

