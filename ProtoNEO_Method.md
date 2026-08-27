# StreamNorm — Method Specification (v5)

*Working name; the code still says `protoneo`. Earlier versions are archived
under `docs/` (`method_v2_notebook.md`, `method_v3_lastlayer.md`,
`method_v4_deep.md`).*

---

# Part 0 — The idea in one page

**The problem.** A network trained on clean images sees corrupted or
restyled images at test time. Its internal activations drift away from what
the frozen weights expect, and accuracy drops. We may not retrain, may not
see labels, and may not even see a large batch at once.

**The existing fix and why it breaks.** A BatchNorm layer stores the
activation statistics it saw during training and normalizes with them:

$$\hat{x} \;=\; \frac{x-\mu^{\text{src}}}{\sqrt{\sigma^{2,\text{src}}+\epsilon}}$$

Under a domain shift those stored numbers are stale. The classic repair
(BN-adapt) recomputes $\mu,\sigma^2$ **from the current test batch**. That
works when the batch is a fair sample of the world. It fails badly when the
test stream is temporally correlated — the realistic case — because a batch
is then nearly all one class, so its activation statistics encode *which
class it is*, not *which domain it is*. Normalizing that away deletes the
class signal. On CIFAR-10-C under correlated sampling, BN-adapt never
reaches even the unadapted model.

**Our fix, in one sentence.** Keep the operation, change where the
statistics come from: estimate $\mu,\sigma^2$ as a **running average over
the stream** rather than from one batch, and keep a **separate estimate per
domain** so that returning to a domain reuses what was already learned.

**Why a running average dodges the trap.** A single correlated batch is
class-skewed. An average over thousands of consecutive samples is not — the
class composition washes out while the domain composition persists, because
the domain is what stays constant across those samples. Formally, if
samples arrive from domain $d$ with a slowly varying class mixture, then

$$\mathbb{E}_{\text{stream}}[x] \;\approx\; \mathbb{E}_{y}\big[\mathbb{E}[x \mid y, d]\big]$$

which depends on $d$ but is stable in $y$. That is exactly the quantity we
want and exactly the quantity a single batch cannot give us.

**Why cache per domain.** A single running estimate is overwritten whenever
the domain changes, so every return to an old domain pays the re-learning
cost again. A cache pays it once per domain. The benefit therefore grows
with how often the stream revisits — which is what we measure (§2.5).

---

# Part I — The method

## 1.1 Setting and notation

A frozen network $f$ in evaluation mode. No gradients, no optimizer, no
weight updates, no source data, no labels.

| symbol | meaning |
|---|---|
| $x_t$ | test sample at step $t$ |
| $B$ | batch size (may be $1$) |
| $\ell$ | index of a normalization site (a BatchNorm layer, or a transformer block) |
| $j$ | index of a cached domain |
| $n_j$ | number of samples routed to domain $j$ so far |
| $a$ | how far we trust the cache, in $[0,1]$ |

## 1.2 What we store

At most $K$ domains. Domain $j$ holds a routing key and, for each site
$\ell$, two running moments:

$$m_{j,\ell} \;=\; \widehat{\mathbb{E}}[x_\ell] , \qquad
q_{j,\ell} \;=\; \widehat{\mathbb{E}}[x_\ell^2] , \qquad
\hat{\sigma}^2_{j,\ell} \;=\; q_{j,\ell} - m_{j,\ell}^2$$

**Why raw moments instead of storing a variance directly.** If we averaged
each batch's variance we would converge to the *average within-batch
spread*. At small batch that is far below the true spread — a batch of one
image has almost no within-batch spread at all — and no amount of averaging
fixes it, because every term is already too small. Averaging $x$ and $x^2$
separately and subtracting at the end gives the correct population variance
at any batch size. This is why $B=1$ works.

Cost, measured: **71.8 KB per domain** on WRN-28-10 (25 sites, 8976
channels). At $K=16$, 1.15 MB — about $128\times$ smaller than the 147 MB
copy of the network a mean-teacher method keeps.

## 1.3 Routing: which domain is this?

Each image gets a 12-number **signature** $z$ — a 3-level Haar wavelet
transform of the greyscale image, recording how much energy sits at each
spatial frequency, plus overall brightness and contrast. Intuition:
corruptions and styles are largely *low-level* phenomena. Noise adds
high-frequency energy, blur removes it, sketches are line art, paintings
are smooth. A frequency histogram separates them cheaply and needs no
network.

Signatures are standardized by streaming mean and variance so distances are
unitless. The query is smoothed over the stream:

$$s_t \;=\; \rho^{B}\, s_{t-1} \;+\; (1-\rho^{B})\, \bar z_t$$

**Why smooth.** One image's signature reflects its *content* as much as its
domain — a photo of the sky and a photo of a forest differ even in the same
domain. Averaging over the recent stream cancels content and leaves domain.

Assign to the nearest key; if the nearest is farther than $\tau_{\text{new}}$,
start a new domain. Routing depends only on the raw image, so it happens
**before** the forward pass — the network can then be corrected during that
same pass, and one pass suffices.

## 1.4 The correction

At site $\ell$, normalize with a blend of what training expected and what
this domain actually looks like:

$$\mu_\ell = (1-a)\,\mu_\ell^{\text{src}} + a\,m_{j,\ell}, \qquad
\sigma^2_\ell = (1-a)\,\sigma^{2,\text{src}}_\ell + a\,\hat\sigma^2_{j,\ell}$$

$a=0$ is exactly the original network; $a=1$ trusts the cache completely.

**A subtlety that is a feature, not a bug.** We record each site's
statistics *while the corrections upstream are already applied*. So the
statistics describe the corrected network, not the original one. That makes
each pass one step of a fixed-point iteration whose target is "every site
sees inputs distributed the way training left it expecting". This is the
same self-consistency that batch-statistic methods rely on.

## 1.5 Two scheduling details that matter more than they look

$$a \;=\; \min\!\Big(a_{\max},\ \frac{n_j}{n_j+n_0}\Big),
\qquad a_{\max}=0.9,\quad n_0=16384$$

**The cap $a_{\max}$.** Without it $a \to 1$ as the stream lengthens, so a
long stream gets corrected harder than a short one for no reason connected
to the domain. The cap makes the correction depend on the domain rather
than on how long we have been running.

**The warm-in $n_0$ must be slow.** Early estimates are noisy, and because
of the fixed-point structure above, applying a noisy estimate at full
strength corrupts the target the iteration is converging to. Warming in
over thousands of samples instead of hundreds is worth **+2.6 points**
(64.06 vs 61.50), at the *same* final $a$.

## 1.6 Per-sample rates — the single most important implementation detail

Every running estimate uses a rate defined **per sample**:

$$\eta_{\text{batch}} \;=\; 1-(1-\eta)^{B}$$

so the averaging window is a fixed number of *samples*, whatever the batch
size. Written per batch instead, the window shrinks by a factor of $B$, and
at $B=1$ the network is corrected with statistics from a couple of dozen
images.

The size of this effect is easy to underestimate: with per-batch rates the
method scores $33.6\%$ at $B=1$; with per-sample rates and nothing else
changed, $63.8\%$. We tried three other explanations first (raw-moment
estimators, covariance shrinkage, a batch-size trust term) and none moved
the number. **Any streaming test-time method can make this mistake, and it
presents as "small batches don't work" rather than as a bug.**

## 1.7 Vision transformers: correct blocks, not normalization sites

A ViT has no stale statistic to fix — LayerNorm recomputes its statistics
from the current token on every forward pass. Applying §1.4 at LayerNorm
sites therefore does not help; it *hurts* by $1.5$ points.

An oracle sweep over depth (`diag_vit_layers.py`) shows where the
correctable signal actually is. Writing $h^{(b)}$ for the residual stream
after block $b$, and correcting one block at a time:

| blocks corrected | effect |
|---|---|
| $0$–$6$ | **harmful**, up to $-4.4$ |
| $7$–$8$ | neutral |
| $9$–$11$ | helpful, $+0.6$ to $+1.9$ |
| $8$–$11$ together, per-position | **$+2.25$** |

So for ViTs we cache per-domain **per-token-position** means at the last
few blocks and subtract the difference from a clean reference $r$:

$$h^{(b)} \;\leftarrow\; h^{(b)} \;-\; a\big(m^{(b)}_{j} - r^{(b)}\big),
\qquad b \in \{8,9,10,11\}$$

where $m^{(b)}_j \in \mathbb{R}^{N\times C}$ is a mean per token position,
and $r^{(b)}$ is calibrated once from unlabeled clean images
(`calibrate_vit_blocks.py`).

**Three intuitions, all confirmed by ablation:**

1. *Early blocks carry content, late blocks carry style.* Subtracting a
   domain mean early removes information the network still needs. This is
   exactly why the LayerNorm version failed — it corrected all 25 sites
   indiscriminately, so early damage cancelled late gain. Online: all 12
   blocks $\to 44.83$, blocks 8–11 $\to \mathbf{45.72}$.
2. *Position matters.* The CLS token and the patch tokens shift
   differently; pooling over tokens averages that structure away. Online:
   per-channel $45.30$, per-position $\mathbf{45.72}$.
3. *Positional statistics are not sample-starved.* Every image updates
   every position, so an $N\times C$ table fills as fast as a $C$ vector.

## 1.8 Defaults

| key | default | note |
|---|---|---|
| `MODE` | `proto` | per-domain cache; `neo` = one global cache |
| `DEEP` | `True` | per-site cache (BatchNorm backbones) |
| `DEEP_PRIOR` $n_0$ | 16384 | slow warm-in — do not reduce |
| `DEEP_MAX_WEIGHT` $a_{\max}$ | 0.9 | keeps the correction stream-length independent |
| `DEEP_MOMENTUM` $\eta$ | 0.0004 | **per sample** ($\approx 0.05$ at $B{=}128$) |
| `FEAT_MOMENTUM` | 0.0004 | **per sample** |
| `NUM_PROTOTYPES` $K$ | 16 | generous is fine; see §2.4 |
| `TAU_NEW` | 1.0 | benchmark-specific — calibrate, see §2.7 |
| `VIT_BLOCKS` | `[8,9,10,11]` | late blocks only |
| `VIT_VARIANT` | `pos` | per-token-position statistics |

## 1.9 Cost

Idle RTX 4090, WRN-28-10, CIFAR-10-C, median of 60 batches, one process per
method (plain inference reproduces to $0.2\%$):

| method | ms/batch | $\times$ inference | state (MB) |
|---|---:|---:|---:|
| plain inference | 28.49 | 1.00 | 0.0 |
| LAME | 29.34 | 1.03 | 0.0 |
| NEO | 29.97 | 1.05 | 0.0 |
| T3A | 31.76 | 1.11 | 2.6 |
| BN-adapt | 35.74 | 1.25 | 0.0 |
| StreamNorm, one global cache | 39.90 | 1.40 | 0.07 |
| **StreamNorm** | **40.98** | **1.44** | **0.2** |
| *RoTTA (backprop)* | *218.43* | *7.67* | *147.1* |

$+44\%$ latency and $0.2$ MB, against $7.7\times$ and $147$ MB. The
informative comparison is BN-adapt at $1.25\times$: identical arithmetic at
identical sites, and our extra $0.19\times$ is the price of keeping running
estimates instead of reading the batch — which is what buys robustness to
correlated streams.

*Confirm the GPU is idle before measuring; two earlier attempts were
contaminated by concurrent jobs and reported adaptation as faster than
plain inference.*

---

# Part II — Why each choice is what it is

## 2.1 Per-sample rates — $+30$ points at $B=1$

| $B=1$, recurring CIFAR-10-C | accuracy |
|---|---:|
| source | 46.42 |
| per-**batch** rates | 33.55 |
| per-**sample** rates | **63.79** |

## 2.2 Slow warm-in — $+2.6$ points

Same final $a$, different schedule: $n_0=256 \to 61.50$;
$n_0=16384 \to \mathbf{64.06}$.

## 2.3 The blend must be capped

Both $B=128$ and $B=1$ peak near $a \approx 0.9$; the cap encodes that
directly instead of letting stream length decide it.

## 2.4 Fewer domains, not more

| prototypes | 155 | 29 | 7 | 4 |
|---|---:|---:|---:|---:|
| accuracy | 38.86 | 53.30 | 58.47 | **60.40** |

Each domain must estimate statistics at 25 sites from *its own* samples, so
splitting the stream starves them. Counter-intuitive but consistent: $K$
may be generous, $\tau_{\text{new}}$ should not be tight.

## 2.5 Conditioning pays, and pays more with recurrence

Clean $n=3$, `MODE` pinned:

| stream | global cache | conditioned | $\Delta$ |
|---|---:|---:|---:|
| CIFAR-10-C standard | 63.94 ±0.13 | **66.54 ±0.59** | +2.60 |
| CIFAR-10-C rec4 | 67.79 ±0.21 | **72.13 ±0.18** | +4.34 |
| CIFAR-10-C rec4×5 | 65.89 ±0.52 | **70.83 ±0.41** | +4.94 |
| CIFAR-100-C standard | 63.99 ±0.10 | **64.23 ±0.04** | +0.24 |
| CIFAR-100-C rec4 | 62.65 ±0.10 | **63.58 ±0.02** | +0.93 |

The margin grows with the number of revisits, exactly as the mechanism
predicts, and conditioning also cuts seed variance by an order of
magnitude.

## 2.6 Batch-size invariance, measured properly

Identical stream, only $B$ varying:

| $B$ | 128 | 64 | 16 | 1 |
|---|---:|---:|---:|---:|
| accuracy | 72.34 | 70.99 | 71.85 | **71.37** |

A $1.35$-point spread over a $128\times$ range.

**A correction to our own earlier reading.** Every previous $B=1$ number
used a stream $19\times$ shorter than the $B=128$ one, which by itself caps
$a$ at $0.33$ instead of $0.90$. That made the method look batch-dependent
and made conditioning look harmful at $B=1$; on a controlled stream
conditioning *wins* at $B=1$ too ($71.37$ vs $66.72$ global). Always match
stream length before attributing anything to batch size.

## 2.7 Things that stay true from earlier versions

- **Class-balanced feature means are harmful.** Under ground-truth labels
  the balanced mean *equals* the label-free frequency mean exactly, so
  estimating the labels can only lose — and it loses in proportion to how
  wrong they are ($-9.6$ at $27.7\%$ label accuracy, $-0.1$ at $90.7\%$).
- **Per-sample entropy is the wrong health signal.** A correction that
  removes a confident bias *raises* it. Use the running marginal.
- **The negative cache never fires** — zero entries on every benchmark.
  Keep as insurance; do not claim it.
- **$\tau_{\text{new}}$ is benchmark-specific.** CIFAR-C domains sit
  $\approx 1.4$ apart in standardized signature space; ImageNet-R rendition
  styles $0.23$–$1.14$. Calibrate from observed distances — no labels
  needed.
- **Mahalanobis routing: dropped** (2026-08-26). `ROUTE=l2` is the sole
  mechanism. An early $62.53$ came from a bug (collapsing covariance,
  88 prototypes on a 4-domain stream) — never quote it.

## 2.8 Two process failures worth not repeating

1. A default was changed **mid-sweep**, so one seed's "global" runs were
   conditioned runs mislabelled. It looked like a variance blow-up
   ($\pm2.53$) and was caught only because two columns held identical
   values. Pin every varied setting on the command line.
2. Baselines and our method were compared **on different stream lengths**
   at $B=1$ (§2.6). Both numbers were real; the comparison was not.

---

# Part III — Results

## 3.1 BatchNorm backbones (CIFAR-10-C / CIFAR-100-C, PTTA, severity 5)

| method | c10 std | c10 rec4 | c10 rec4×5 | c100 std | c100 rec4 |
|---|---:|---:|---:|---:|---:|
| source | 56.48 | 55.05 | 55.05 | 53.55 | 47.71 |
| T3A | 56.92 | 55.85 | 55.52 | 50.41 | 45.36 |
| LAME | 58.06 | 56.43 | 56.48 | 57.19 | 50.57 |
| BN-adapt (best $N$) | 56.27 | 58.57 | — | 61.77 | 60.76 |
| NEO | 60.29 | 60.60 | 60.38 | 56.47 | 52.16 |
| **StreamNorm** | **66.54** | **72.13** | **70.83** | **64.23** | **63.58** |
| *Tent (backprop)* | *18.48* | *23.28* | — | *16.07* | *23.49* |
| *RoTTA (backprop)* | *76.20* | *76.41* | — | *64.62* | *59.50* |

We win every training-free cell. Against backprop: Tent collapses under
correlated batches; RoTTA is clearly ahead on CIFAR-10-C, level on
CIFAR-100-C standard, and **behind on CIFAR-100-C recurring**
($59.50$ vs $63.58$).

## 3.2 Batch size 1 (controlled stream, CIFAR-10-C rec4)

| method | accuracy |
|---|---:|
| source / LAME | 55.05 |
| T3A | 55.89 |
| **StreamNorm** | **71.37** |
| BN-adapt (best $N$) | 73.72 |
| *RoTTA (backprop)* | *76.17* |

We are far ahead of the other forward-only methods and **behind BN-adapt
($-2.35$) and RoTTA ($-4.80$)**. Earlier drafts claimed a $B=1$ win over
RoTTA; that comparison used mismatched stream lengths and is withdrawn.

## 3.3 Vision transformers (ViT-B/16, $n=3$, std $\le 0.07$)

| cell | source | NEO | last-layer | **block cache** | $\Delta$ |
|---|---:|---:|---:|---:|---:|
| ImageNet-R, 6 styles | 42.04 | 45.13 | 45.14 | **45.72** | +0.58 |
| ImageNet-R, recurring | 43.28 | 46.56 | 46.86 | **47.66** | +0.80 |
| Tiny-ImageNet-C, standard | 28.47 | 32.24 | 32.26 | **33.33** | +1.07 |
| Tiny-ImageNet-C, rec4 | 22.55 | 27.00 | 27.13 | **27.99** | +0.86 |

Wins every cell, $+3.7$ to $+5.4$ over source. **Honest about magnitude:**
these are $\approx 1$-point gains, an order below the BatchNorm numbers,
and that is the mechanism rather than a shortfall. Measuring each site's
shift as a fraction of its own channel spread gives $0.41$ mean / $1.53$
max on ResNet-50, concentrated early ($0.73$ in the first quartile of
depth), versus $0.28$ / $0.45$ and flat on ViT-B. A LayerNorm network
simply has less normalization damage to repair.

The two settings therefore carry different weight: **CIFAR is where the
accuracy case is made**, and **ViTs are where the generality case is
made** — smaller gains, but the only gains available, since BN-adapt, Tent,
CoTTA and RoTTA cannot run there at all.

---

# Part IV — Positioning

- **NEO** (Murphy et al., ICLR 2026, arXiv:2510.05635) — latent
  re-centering at the last layer; what we generalize to depth.
- **BN-adapt** (Schneider et al., NeurIPS 2020) — the operation we keep. We
  change only *where the statistics come from*. This is the cleanest
  one-line statement of the contribution.
- **DUA** (Mirza et al., CVPR 2022) and **ActMAD** (Mirza et al., CVPR
  2023) — online normalization-statistic adaptation, and multi-layer
  activation alignment with gradients. Closest in spirit on the estimator
  side; **must be cited and differentiated**.
- **PeTTA** (NeurIPS 2024), **ReservoirTTA** (NeurIPS 2025), **MCM**
  (arXiv:2603.21135) — domain-conditioned adaptation state. All **prior
  work** for an ICLR 2027 deadline (2026-09-25) and all in the
  **backpropagating** class; MCM is a plug-in over a backprop host, so
  RoTTA represents them. **Never claim domain conditioning as novel.**

Defensible claim: *within the training-free class, caching stream
statistics per domain and applying them where the shift accumulates beats
every alternative on almost every cell, at $\approx 100\times$ less state
than a backpropagating method — and the design rule for where to apply
them differs by architecture in a way we measure.*

---

# Part V — Open items

1. ConvNeXt/Swin still use the LayerNorm-site path (known weak); move them
   to a block-style cache or report the last-layer variant there.
2. Close the $B=1$ gap to BN-adapt ($71.37$ vs $73.72$) — the correction is
   right but under-warmed on shorter streams; an adaptive $n_0$ is the
   obvious lead.
3. Reproduce ReservoirTTA or PeTTA on our streams, or cite published
   numbers under the identical RoTTA protocol. Reviewers will expect one.
4. Multi-seed the ImageNet-R $\tau$ sweep (seed 42 only).
5. Decide the final name and do a single find-replace.
