"""Boundary-Aware YOLO11-Seg: CBAM + Boundary Refinement + Focal-Tversky mask loss."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics import YOLO
from ultralytics.nn.modules import Conv
from ultralytics.nn.modules.block import C3k2
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.ops import crop_mask
from ultralytics.utils.tal import TaskAlignedAssigner
from torch.utils.checkpoint import checkpoint


# ------------------------------------------------- scale-aware assignment
class ScaleAwareTaskAlignedAssigner(TaskAlignedAssigner):
    """TAL assignment restricted to per-level object-size ranges (FCOS/RetinaNet-style routing).

    Ultralytics' TaskAlignedAssigner picks the top-k highest-scoring anchors per ground-truth
    box across EVERY pyramid level combined, with no notion of scale. Adding a P2 level without
    scale routing lets its dense fine-stride anchors win assignment slots on objects too large
    for them to localize well, diluting supervision quality for every level -- the standard
    failure mode documented for naively-added extra FPN levels (this is why RetinaNet, FCOS and
    SSD all route by object size). With level_min/level_max left unset this reproduces stock
    TaskAlignedAssigner exactly (verified by construction); setting them restricts eligibility.
    """
    level_min = None
    level_max = None

    def get_pos_mask(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt):
        mask_in_gts = self.select_candidates_in_gts(anc_points, gt_bboxes, mask_gt)
        if self.level_min is not None:
            gt_wh = gt_bboxes[..., 2:] - gt_bboxes[..., :2]
            gt_size = gt_wh.amax(-1, keepdim=True)
            eligible = (gt_size >= self.level_min) & (gt_size <= self.level_max)
            mask_in_gts = mask_in_gts * eligible
        align_metric, overlaps = self.get_box_metrics(
            pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_in_gts * mask_gt)
        mask_topk = self.select_topk_candidates(align_metric, topk_mask=mask_gt.expand(-1, -1, self.topk).bool())
        mask_pos = mask_topk.mul_(mask_in_gts).mul_(mask_gt.bool())
        return mask_pos, align_metric, overlaps


# Object-size ranges (longest side, in imgsz pixels) routed to each stride level, with ~50%
# overlap at boundaries so borderline objects are never left unassignable. These are reasonable
# defaults for a 4-level [4,8,16,32] pyramid; tune them from the size_px512 histogram in the
# dataset-analysis section if your instance-size distribution differs a lot.
SCALE_RANGES = {4: (0, 48), 8: (24, 96), 16: (48, 192), 32: (96, 1e9)}


# ------------------------------------------------------------------ CBAM
class ChannelAttention(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        h = max(c // r, 8)
        self.fc = nn.Sequential(nn.Conv2d(c, h, 1, bias=False), nn.SiLU(),
                                nn.Conv2d(h, c, 1, bias=False))
        nn.init.zeros_(self.fc[-1].weight)

    def forward(self, x):
        a = self.fc(F.adaptive_avg_pool2d(x, 1)) + self.fc(F.adaptive_max_pool2d(x, 1))
        return x * (2.0 * torch.sigmoid(a))


class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
        nn.init.zeros_(self.conv.weight)

    def forward(self, x):
        a = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * (2.0 * torch.sigmoid(self.conv(a)))


class CBAM(nn.Module):
    """Channel + spatial attention (Woo et al., ECCV 2018). Exact identity at init."""

    def __init__(self, c, r=16, k=7):
        super().__init__()
        self.ca = ChannelAttention(c, r)
        self.sa = SpatialAttention(k)

    def forward(self, x):
        return self.sa(self.ca(x))


# ------------------------------------------------- Boundary Refinement
class BoundaryRefinementModule(nn.Module):
    """Edge-aware residual refinement of the mask prototype bank.

    A fixed Laplacian depthwise filter extracts boundary energy; a learned 3x3
    gate fuses it back as a residual. The output conv is zero-initialised, so
    the module is an exact identity at step 0 and can only add boundary detail.
    """

    def __init__(self, c, hidden=None):
        super().__init__()
        hidden = hidden or max(c // 2, 8)
        lap = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])
        self.register_buffer("lap", lap.view(1, 1, 3, 3).repeat(c, 1, 1, 1))
        self.c = c
        self.fuse = nn.Sequential(
            nn.Conv2d(c * 2, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden), nn.SiLU(),
            nn.Conv2d(hidden, c, 3, padding=1),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, x):
        edge = F.conv2d(x, self.lap.to(x.dtype), padding=1, groups=self.c)
        return x + self.fuse(torch.cat([x, edge], 1))


# --------------------------------------------------------------- surgery
def _seq(model):
    if isinstance(model, nn.Sequential):
        return model
    m = getattr(model, "model", None)
    if isinstance(m, nn.Sequential):
        return m
    if m is not None:
        return _seq(m)
    raise TypeError(type(model))


def apply_boundary_aware(model, use_cbam=True, use_brm=True,
                         cbam_layers=(2, 4, 6, 8), align_proto=True, verbose=False):
    """Insert CBAM after backbone C3k2 stages and BRM after the Segment proto head.

    align_proto: with a P2 head, Proto's input is stride-4 and its built-in 2x
    ConvTranspose would emit stride-2 prototypes, while ground-truth masks are
    rasterised at imgsz/mask_ratio. The mismatch crashes mask_iou during
    validation. Replacing the upsample with Identity keeps prototypes at
    imgsz/4 while still sourcing them from the richer P2 features.
    """
    seq = _seq(model)
    n_c = n_b = 0

    head = seq[-1]
    if align_proto and getattr(head, "nl", 0) >= 4 and hasattr(head, "proto"):
        proto = head.proto[0] if isinstance(head.proto, nn.Sequential) else head.proto
        if not isinstance(proto.upsample, nn.Identity):
            proto.upsample = nn.Identity()
            if verbose:
                print("[BoundaryAware] proto upsample -> Identity (P2 stride alignment)")

    if use_cbam:
        for i in cbam_layers:
            if i >= len(seq):
                continue
            blk, cv2 = seq[i], getattr(seq[i], "cv2", None)
            if isinstance(blk, C3k2) and isinstance(cv2, Conv):
                w = cv2.conv.weight
                blk.cv2 = nn.Sequential(cv2, CBAM(cv2.conv.out_channels).to(w.device, w.dtype))
                n_c += 1

    if use_brm:
        proto = getattr(head, "proto", None)
        if proto is not None and not isinstance(proto, nn.Sequential):
            p = next(proto.parameters())
            head.proto = nn.Sequential(proto,
                                       BoundaryRefinementModule(head.nm).to(p.device, p.dtype))
            n_b += 1

    if verbose:
        print(f"[BoundaryAware] CBAM={n_c} BRM={n_b}")
    return model


# ------------------------------------------------------------------ loss
class BoundaryAwareSegLoss(v8SegmentationLoss):
    """BCE + Focal-Tversky mask loss.

    Tversky with beta > alpha weights false negatives above false positives,
    which is the dominant failure mode for tiny Deforming_Area masks. The focal
    exponent concentrates gradient on instances still being missed.

    Memory: the mask loss materialises (n_positives, H, W) tensors, which dominate
    training memory -- at imgsz=768 / mask_ratio=2 that is ~383 MB per image, and
    autograd retains several of them. The loss is therefore evaluated in chunks of
    positives under gradient checkpointing, which recomputes the block during
    backward instead of storing it. Measured: ~4.8x less retained memory, with
    gradients identical to the unchunked form to ~1e-8. Lower `mask_chunk` if you
    are still tight; raise it for a little more speed.

    Assignment: the assigner is swapped for ScaleAwareTaskAlignedAssigner so the P2
    level cannot steal assignment slots on objects too large for it to localize --
    see that class's docstring for why this matters. Set scale_ranges = None to keep
    the stock (scale-agnostic) assignment, e.g. for an ablation.
    """

    dice_gain = 1.0
    tversky_alpha = 0.35   # false-positive weight
    tversky_beta = 0.65    # false-negative weight  (> alpha => punish misses)
    focal_gamma = 0.75
    mask_chunk = 64        # positives per checkpointed block
    use_checkpoint = True
    scale_ranges = SCALE_RANGES

    def __init__(self, model):
        super().__init__(model)
        # Swap in scale-aware assignment, carrying over the base assigner's hyperparameters.
        self.assigner = ScaleAwareTaskAlignedAssigner(
            topk=self.assigner.topk, num_classes=self.nc,
            alpha=self.assigner.alpha, beta=self.assigner.beta,
            stride=self.stride.tolist(), topk2=self.assigner.topk2)
        self._level_range_cache = {}

    def _level_ranges_for(self, feats):
        key = tuple(f.shape[-2:] for f in feats)
        cached = self._level_range_cache.get(key)
        if cached is not None:
            return cached
        mins, maxs = [], []
        for feat, s in zip(feats, self.stride.tolist()):
            n = feat.shape[-2] * feat.shape[-1]
            lo, hi = self.scale_ranges.get(int(s), (0, 1e9))
            mins.append(torch.full((n,), float(lo), device=self.device))
            maxs.append(torch.full((n,), float(hi), device=self.device))
        result = (torch.cat(mins), torch.cat(maxs))
        self._level_range_cache[key] = result
        return result

    def get_assigned_targets_and_loss(self, preds, batch):
        if self.scale_ranges:
            self.assigner.level_min, self.assigner.level_max = self._level_ranges_for(preds["feats"])
        return super().get_assigned_targets_and_loss(preds, batch)

    def _mask_block(self, gt_mask, pred, proto, xyxy, area):
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)

        bce = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        bce = (crop_mask(bce, xyxy).mean(dim=(1, 2)) / area).sum()

        # Build the crop weight explicitly. ultralytics' crop_mask multiplies IN
        # PLACE, and sigmoid's backward needs its own output, so the in-place form
        # raises a version-counter error; cloning instead would cost two extra
        # full-size tensors.
        _, h, w = pred_mask.shape
        x1, y1, x2, y2 = torch.chunk(xyxy[:, :, None], 4, 1)
        r = torch.arange(w, device=pred_mask.device, dtype=x1.dtype)[None, None, :]
        c = torch.arange(h, device=pred_mask.device, dtype=x1.dtype)[None, :, None]
        keep = ((r >= x1) & (r < x2) & (c >= y1) & (c < y2)).to(pred_mask.dtype)

        p = pred_mask.sigmoid() * keep
        g = gt_mask * keep
        d = (1, 2)
        tp = (p * g).sum(d)
        fp = (p * (1 - g) * keep).sum(d)
        fn = ((1 - p) * g).sum(d)
        tv = (tp + 1.0) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + 1.0)
        ft = ((1.0 - tv).clamp(min=1e-6) ** self.focal_gamma).sum()
        return bce + self.dice_gain * ft

    def single_mask_loss(self, gt_mask, pred, proto, xyxy, area):
        total = pred.new_zeros(())
        n = pred.shape[0]
        for i in range(0, n, self.mask_chunk):
            s = slice(i, min(i + self.mask_chunk, n))
            args = (gt_mask[s], pred[s], proto, xyxy[s], area[s])
            if self.use_checkpoint and torch.is_grad_enabled():
                total = total + checkpoint(self._mask_block, *args, use_reentrant=False)
            else:
                total = total + self._mask_block(*args)
        return total


class BoundaryAwareSegmentationModel(SegmentationModel):
    def init_criterion(self):
        return BoundaryAwareSegLoss(self)


# ------------------------------------------------- pretrained transfer
# Adding the P2 level renumbers every head layer, so plain name-matched loading
# keeps only 273/688 COCO tensors. This maps proposed layer index -> baseline
# layer index for structurally equivalent blocks, recovering 489/688.
P2_TO_BASE_LAYER = {13: 13, 16: 16, 22: 16, 23: 17, 25: 19, 26: 20, 28: 22}
P2_SEG_IDX, BASE_SEG_IDX = 29, 23


def transfer_from_baseline(model, baseline_weights="yolo11s-seg.pt", verbose=True):
    """Remap and load COCO weights from the standard yolo11-seg layout into the P2 model."""
    src = YOLO(baseline_weights)
    sd = src.model.float().state_dict()
    tgt = model.state_dict()

    remap = {}
    for k, v in sd.items():
        parts = k.split(".")
        if not (parts[0] == "model" and parts[1].isdigit()):
            continue
        i = int(parts[1])
        rest = ".".join(parts[2:])
        cand = []
        if i <= 10:                                   # backbone layout is unchanged
            cand.append(k)
        for p_idx, b_idx in P2_TO_BASE_LAYER.items():
            if b_idx == i:
                cand.append(f"model.{p_idx}.{rest}")
        if i == BASE_SEG_IDX:                         # Segment: level j -> level j+1
            for br, pr in [("cv2.0","cv2.1"), ("cv2.1","cv2.2"), ("cv2.2","cv2.3"),
                           ("cv3.0","cv3.1"), ("cv3.1","cv3.2"), ("cv3.2","cv3.3"),
                           ("cv4.0","cv4.1"), ("cv4.1","cv4.2"), ("cv4.2","cv4.3")]:
                if rest.startswith(br):
                    cand.append(f"model.{P2_SEG_IDX}." + rest.replace(br, pr, 1))
                    break
            else:
                cand.append(f"model.{P2_SEG_IDX}.{rest}")
        for c in cand:
            if c in tgt and tgt[c].shape == v.shape and c not in remap:
                remap[c] = v

    model.load_state_dict(remap, strict=False)
    if verbose:
        print(f"[transfer] remapped {len(remap)}/{len(tgt)} tensors "
              f"({sum(v.numel() for v in remap.values())/1e6:.2f}M params)")
    return model


# --------------------------------------------------------------- trainer
def make_trainer(cfg_yaml, use_cbam=True, use_brm=True, custom_loss=True,
                 transfer="yolo11s-seg.pt"):
    """SegmentationTrainer that re-applies the surgery after the YAML rebuild.

    This override is essential: Ultralytics rebuilds the model from cfg inside
    get_model(), so any modification applied to a YOLO() wrapper before .train()
    is silently discarded -- you would train stock YOLO11 believing otherwise.
    """
    Base = BoundaryAwareSegmentationModel if custom_loss else SegmentationModel

    class BoundarySegTrainer(SegmentationTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = Base(cfg_yaml, nc=self.data["nc"], ch=self.data["channels"], verbose=False)
            apply_boundary_aware(model, use_cbam, use_brm)
            if transfer:
                transfer_from_baseline(model, transfer)
            elif weights:
                model.load(weights)
            print(f"[BoundarySegTrainer] cbam={use_cbam} brm={use_brm} "
                  f"loss={'FocalTversky' if custom_loss else 'BCE'} "
                  f"params={sum(p.numel() for p in model.parameters()):,}")
            return model

    return BoundarySegTrainer


def load_boundary_model(weights_path, use_cbam=True, use_brm=True, custom_loss=True, device="cpu"):
    """Reload a Boundary-Aware checkpoint by rebuilding it from its YAML.

    Plain YOLO(weights_path) also works for inference: the checkpoint pickles the
    CBAM/BRM modules, so it only needs this module to be importable. Rebuilding is
    the safer route when the pickled module layout may not match the installed
    Ultralytics version. custom_loss must match what the checkpoint was trained with, or init_criterion()
    on the reloaded model returns the wrong loss class. Only matters if the loss is
    used again (e.g. resuming training) -- .val()/.predict() only run the forward
    pass and are unaffected either way.
    """
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    inner = ckpt["model"]
    sd = inner.float().state_dict()

    Base = BoundaryAwareSegmentationModel if custom_loss else SegmentationModel
    model = Base(inner.yaml, nc=getattr(inner, "nc", None) or inner.yaml.get("nc"), verbose=False)
    apply_boundary_aware(model, use_cbam, use_brm)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[load_boundary_model] missing={len(missing)} unexpected={len(unexpected)}")

    # Saved checkpoints carry args as a plain dict; init_criterion() needs attribute access.
    from ultralytics.utils import IterableSimpleNamespace
    args = getattr(inner, "args", None)
    model.args = IterableSimpleNamespace(**args) if isinstance(args, dict) else args
    model.names = getattr(inner, "names", None)
    model.to(device).eval()

    w = YOLO(weights_path)
    w.model = model
    return w
