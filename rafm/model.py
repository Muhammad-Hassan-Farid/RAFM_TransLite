"""RAFM-TransLite (Sec. 3.2, Eq. 2-9, Fig. 1).

Resolution flow for a 256x256 input (widths = (c0, c1, c2, c3)):

    s0 = l(X)                         256x256, c0
    E0 = mp(l(l(s0)))                 128x128, c0
    s_k = l(E_{k-1})                  (k = 1..3) at 128, 64, 32
    E_k = mp(ReLU[BN(f(BN(f(s_k)))) + f(l(l(E_{k-1})))])   -> 64, 32, 16
    D0  = FMTB(E3)                    16x16, c3
    Decoder stage j = 1..4 uses skip s_{4-j} (s3, s2, s1, s0):
        F_j = RAFM(s) + l(up(D_{j-1}))                                   (Eq. 7)
        D_j = ReLU[f(l(l(up(D_{j-1})))) + BN(f(BN(f(F_j))))]             (Eq. 8)
    logits = f1x1(l(D_4)); X_out = sigmoid(logits) (Eq. 9)

The revised manuscript explicitly uses D_4, not the skip fusion tensor F_4.
forward() returns logits for numerically stable BCEWithLogitsLoss; predict_proba()
applies the paper's final sigmoid.

Ablation switches (Table 12):
    skip       : "rafm" | "raam" | "plain"
    bottleneck : "fm" (Swin + focal modulation, proposed) | "msa" (standard Swin) | "none"
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvUnit, ConvBN, RAFM, FMTB


class EncoderStage(nn.Module):
    """Eq. 4-5."""

    def __init__(self, cin, cout):
        super().__init__()
        self.skip = ConvUnit(cin, cout)                                        # s_k = l(E_{k-1})
        self.a = nn.Sequential(ConvBN(cout, cout), ConvBN(cout, cout))        # BN(f(BN(f(s_k))))
        self.b = nn.Sequential(ConvUnit(cin, cout), ConvUnit(cout, cout),
                               nn.Conv2d(cout, cout, 3, padding=1))           # f(l(l(E_{k-1})))

    def forward(self, e_prev):
        s = self.skip(e_prev)
        e = F.max_pool2d(F.relu(self.a(s) + self.b(e_prev)), 2)
        return s, e



class SESkip(nn.Module):
    """Squeeze-and-excitation control; multiplicative channel attention."""
    def __init__(self, dim, reduction=4):
        super().__init__()
        mid = max(1, dim // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(dim, mid, 1), nn.ReLU(inplace=True),
                                 nn.Conv2d(mid, dim, 1))

    def forward(self, x):
        return x * torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)))


class ECASkip(nn.Module):
    """Efficient channel attention control using 1D channel convolution."""
    def __init__(self, dim, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        gate = F.adaptive_avg_pool2d(x, 1).squeeze(-1).transpose(1, 2)
        gate = self.conv(gate).transpose(1, 2).unsqueeze(-1).sigmoid()
        return x * gate


class CBAMSkip(nn.Module):
    """Channel and spatial attention control (average/max channel descriptors)."""
    def __init__(self, dim, reduction=4):
        super().__init__()
        mid = max(1, dim // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(dim, mid, 1, bias=False), nn.ReLU(inplace=True),
                                 nn.Conv2d(mid, dim, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        c = (self.mlp(F.adaptive_avg_pool2d(x, 1)) +
             self.mlp(F.adaptive_max_pool2d(x, 1))).sigmoid()
        y = x * c
        spatial = torch.cat((y.mean(1, keepdim=True), y.amax(1, keepdim=True)), dim=1)
        return y * self.spatial(spatial).sigmoid()


class DWConvContextBlock(nn.Module):
    """Convolution-only local-context bottleneck: depthwise + pointwise residual block."""
    def __init__(self, dim, kernel_size=3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim, bias=False),
            nn.BatchNorm2d(dim), nn.GELU(), nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim))

    def forward(self, x):
        return F.gelu(x + self.block(x))


class ConvMLPContextBlock(nn.Module):
    """Convolutional context + channel MLP, matched bottleneck design depth/width."""
    def __init__(self, dim, kernel_size=3, mlp_ratio=8.0):
        super().__init__()
        from .blocks import LayerNorm2d, Mlp
        self.norm1 = LayerNorm2d(dim)
        self.conv = nn.Sequential(nn.Conv2d(dim, dim, kernel_size,
                                             padding=kernel_size // 2, groups=dim, bias=False),
                                  nn.GELU(), nn.Conv2d(dim, dim, 1))
        self.norm2 = LayerNorm2d(dim)
        self.mlp = Mlp(dim, ratio=mlp_ratio)

    def forward(self, x):
        x = x + self.conv(self.norm1(x))
        return x + self.mlp(self.norm2(x))

class DecoderStage(nn.Module):
    """Eq. 7-8."""

    def __init__(self, cin, cskip, skip_kind="rafm", focal_level=2,
                 region_kernel=3, focal_window=3, focal_factor=2,
                 use_region=True, use_global=True, use_local=True,
                 region_passes=2, region_pool="max", fusion="add"):
        super().__init__()
        if fusion not in ("add", "concat"):
            raise ValueError(f"Unsupported skip fusion: {fusion}")
        self.fusion = fusion
        self.cat_proj = nn.Conv2d(2 * cskip, cskip, 1) if fusion == "concat" else None
        self.skip_kind = skip_kind
        refine_kwargs = dict(use_region=use_region, use_global=use_global,
                             use_local=use_local, region_passes=region_passes,
                             region_pool=region_pool)
        if skip_kind == "rafm":
            self.refine = RAFM(cskip, use_fmb=True, focal_level=focal_level,
                               region_kernel=region_kernel, focal_window=focal_window,
                               focal_factor=focal_factor, **refine_kwargs)
        elif skip_kind == "raam":
            self.refine = RAFM(cskip, use_fmb=False, focal_level=focal_level,
                               region_kernel=region_kernel, focal_window=focal_window,
                               focal_factor=focal_factor, **refine_kwargs)
        elif skip_kind == "plain":
            self.refine = nn.Identity()
        elif skip_kind == "conv":
            self.refine = ConvUnit(cskip, cskip)
        elif skip_kind == "se":
            self.refine = SESkip(cskip)
        elif skip_kind == "eca":
            self.refine = ECASkip(cskip)
        elif skip_kind == "cbam":
            self.refine = CBAMSkip(cskip)
        elif skip_kind == "focal_only":
            from .blocks import FocalModulation
            self.refine = FocalModulation(cskip, focal_level=focal_level,
                                          focal_window=focal_window, focal_factor=focal_factor)
        elif skip_kind == "residual_rafm":
            self.refine = RAFM(cskip, use_fmb=True, focal_level=focal_level,
                               region_kernel=region_kernel, focal_window=focal_window,
                               focal_factor=focal_factor, **refine_kwargs)
        else:
            raise ValueError(skip_kind)
        self.up_proj = ConvUnit(cin, cskip)                                    # l(up(D))
        self.res = nn.Sequential(ConvUnit(cin, cskip), ConvUnit(cskip, cskip),
                                 nn.Conv2d(cskip, cskip, 3, padding=1))   # f(l(l(up(D))))
        self.fuse = nn.Sequential(ConvBN(cskip, cskip), ConvBN(cskip, cskip))  # BN(f(BN(f(F))))

    def forward(self, d_prev, s):
        u = F.interpolate(d_prev, size=s.shape[-2:], mode="bilinear", align_corners=False)
        sr = self.refine(s)
        if self.skip_kind == "residual_rafm":
            sr = s + sr
        up = self.up_proj(u)
        f = sr + up if self.fusion == "add" else self.cat_proj(torch.cat((sr, up), dim=1))
        return f, F.relu(self.res(u) + self.fuse(f))


class RAFMTransLite(nn.Module):
    def __init__(self, in_ch=3, num_classes=1, widths=(8, 16, 32, 64),
                 skip="rafm", bottleneck="fm", window=8, fmtb_depth=2,
                 mlp_ratio=8.0, heads=4, focal_level=2,
                 region_kernel=3, focal_window=3, focal_factor=2,
                 use_region=True, use_global=True, use_local=True,
                 region_passes=2, region_pool="max", skip_mask=(1, 1, 1, 1),
                 shifted_windows=True, fusion="add"):
        super().__init__()
        if len(skip_mask) != 4 or any(x not in (0, 1, False, True) for x in skip_mask):
            raise ValueError("skip_mask must contain four binary entries (deepest to shallowest)")
        if window < 1 or fmtb_depth < 0:
            raise ValueError("window must be >=1 and fmtb_depth must be >=0")
        c0, c1, c2, c3 = widths
        self.config = dict(widths=tuple(widths), skip=skip, bottleneck=bottleneck,
                           window=window, fmtb_depth=fmtb_depth, mlp_ratio=mlp_ratio, heads=heads,
                           focal_level=focal_level, region_kernel=region_kernel,
                           focal_window=focal_window, focal_factor=focal_factor,
                           use_region=use_region, use_global=use_global,
                           use_local=use_local, region_passes=region_passes,
                           region_pool=region_pool, skip_mask=tuple(skip_mask),
                           shifted_windows=shifted_windows, fusion=fusion)
        # stem: s0 and E0 (Eq. 2-3)
        self.s0 = ConvUnit(in_ch, c0)
        self.e0 = nn.Sequential(ConvUnit(c0, c0), ConvUnit(c0, c0))
        # encoder stages 1..3 (Eq. 4-5)
        self.enc = nn.ModuleList([EncoderStage(c0, c1), EncoderStage(c1, c2), EncoderStage(c2, c3)])
        # bottleneck (Eq. 6)
        if bottleneck == "none":
            self.bottleneck = nn.Identity()
        elif bottleneck in ("dwconv3", "dwconv5"):
            kw = 3 if bottleneck == "dwconv3" else 5
            self.bottleneck = nn.Sequential(*[DWConvContextBlock(c3, kw)
                                              for _ in range(fmtb_depth)])
        elif bottleneck == "conv_mlp":
            self.bottleneck = nn.Sequential(*[ConvMLPContextBlock(c3, 3, mlp_ratio)
                                              for _ in range(fmtb_depth)])
        else:
            self.bottleneck = FMTB(c3, window, bottleneck, fmtb_depth, mlp_ratio, heads,
                                   focal_level=focal_level, focal_window=focal_window,
                                   focal_factor=focal_factor,
                                   shifted_windows=shifted_windows)
        # decoder: skips s3, s2, s1, s0
        skip_kinds = [skip if enabled else "plain" for enabled in skip_mask]
        ref_kw = dict(use_region=use_region, use_global=use_global,
                      use_local=use_local, region_passes=region_passes,
                      region_pool=region_pool, fusion=fusion)
        self.dec = nn.ModuleList([
            DecoderStage(cin, cs, kind, focal_level, region_kernel, focal_window,
                         focal_factor, **ref_kw)
            for (cin, cs), kind in zip(((c3, c3), (c3, c2), (c2, c1), (c1, c0)), skip_kinds)
        ])
        # head (Eq. 9)
        self.head = nn.Sequential(ConvUnit(c0, c0), nn.Conv2d(c0, num_classes, 1))

    def forward(self, x):
        s0 = self.s0(x)
        e = F.max_pool2d(self.e0(s0), 2)
        skips = [s0]
        for stage in self.enc:
            s, e = stage(e)
            skips.append(s)
        d = self.bottleneck(e)
        f = None
        for stage, s in zip(self.dec, reversed(skips)):
            f, d = stage(d, s)
        return self.head(d)  # logits for BCEWithLogits; Eq. 9 uses D4

    def predict_proba(self, x):
        """Final sigmoid probability map X_out as defined in manuscript Eq. 9."""
        return self.forward(x).sigmoid()


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Core six configurations retain their original parameter names and semantics.
# The extended entries below are NEW proposed experiments, not published results.
VARIANTS = {
    # Original six-way architecture ablation (not claimed to reproduce historical weights).
    "baseline":            dict(skip="plain", bottleneck="none"),
    "baseline_raam":       dict(skip="raam", bottleneck="none"),
    "baseline_rafm":       dict(skip="rafm", bottleneck="none"),
    "raam_swin":           dict(skip="raam", bottleneck="msa"),
    "rafm_swin":           dict(skip="rafm", bottleneck="msa"),
    "rafm_translite":      dict(skip="rafm", bottleneck="fm"),
    # Missing cells of the matched 3(skip) x 3(bottleneck) design.
    "plain_swin":         dict(skip="plain", bottleneck="msa"),
    "plain_fmtb":         dict(skip="plain", bottleneck="fm"),
    "raam_fmtb":          dict(skip="raam", bottleneck="fm"),
    # NEW: non-RAFM comparator modules at identical four skip stages and fixed FMTB.
    "skip_conv3":          dict(skip="conv", bottleneck="fm"),
    "skip_se":             dict(skip="se", bottleneck="fm"),
    "skip_eca":            dict(skip="eca", bottleneck="fm"),
    "skip_cbam":           dict(skip="cbam", bottleneck="fm"),
    "skip_focal_only":     dict(skip="focal_only", bottleneck="fm"),
    "skip_residual_rafm":  dict(skip="residual_rafm", bottleneck="fm"),
    # NEW: convolution-only bottlenecks with RAFM skips unchanged.
    "rafm_dwconv3":       dict(skip="rafm", bottleneck="dwconv3"),
    "rafm_dwconv5":       dict(skip="rafm", bottleneck="dwconv5"),
    "rafm_conv_mlp":      dict(skip="rafm", bottleneck="conv_mlp"),
    "rafm_concat_fusion": dict(skip="rafm", bottleneck="fm", fusion="concat"),
    # NEW: group/region/global branch interactions and focal controls.
    "rafm_no_region_global": dict(skip="rafm", bottleneck="fm", use_region=False, use_global=False),
    "rafm_region_k7":     dict(skip="rafm", bottleneck="fm", region_kernel=7),
    "focal_level4":       dict(skip="rafm", bottleneck="fm", focal_level=4),
    # RAFM mechanism/component ablations around the complete model.
    "rafm_no_region":     dict(skip="rafm", bottleneck="fm", use_region=False),
    "rafm_no_global":     dict(skip="rafm", bottleneck="fm", use_global=False),
    "rafm_no_local":      dict(skip="rafm", bottleneck="fm", use_local=False),
    "rafm_one_region":    dict(skip="rafm", bottleneck="fm", region_passes=1),
    "rafm_avg_region":    dict(skip="rafm", bottleneck="fm", region_pool="avg"),
    "rafm_region_k1":     dict(skip="rafm", bottleneck="fm", region_kernel=1),
    "rafm_region_k5":     dict(skip="rafm", bottleneck="fm", region_kernel=5),
    # Which decoder scales receive RAFM? Order: deepest decoder skip 32x32 -> shallowest 256x256.
    "rafm_deep_only":     dict(skip="rafm", bottleneck="fm", skip_mask=(1,0,0,0)),
    "rafm_shallow_only":  dict(skip="rafm", bottleneck="fm", skip_mask=(0,0,0,1)),
    "rafm_deep_pair":     dict(skip="rafm", bottleneck="fm", skip_mask=(1,1,0,0)),
    "rafm_mid_pair":      dict(skip="rafm", bottleneck="fm", skip_mask=(0,1,1,0)),
    "rafm_shallow_pair":  dict(skip="rafm", bottleneck="fm", skip_mask=(0,0,1,1)),
    "rafm_no_deep":       dict(skip="rafm", bottleneck="fm", skip_mask=(0,1,1,1)),
    "rafm_no_shallow":    dict(skip="rafm", bottleneck="fm", skip_mask=(1,1,1,0)),
    # Context modelling and focal hyperparameters.
    "fmtb_depth1":        dict(skip="rafm", bottleneck="fm", fmtb_depth=1),
    "fmtb_depth4":        dict(skip="rafm", bottleneck="fm", fmtb_depth=4),
    "fmtb_no_shift":      dict(skip="rafm", bottleneck="fm", shifted_windows=False),
    "fmtb_window4":       dict(skip="rafm", bottleneck="fm", window=4),
    "fmtb_window16":      dict(skip="rafm", bottleneck="fm", window=16),
    "focal_level1":       dict(skip="rafm", bottleneck="fm", focal_level=1),
    "focal_level3":       dict(skip="rafm", bottleneck="fm", focal_level=3),
    "fmtb_mlp4":         dict(skip="rafm", bottleneck="fm", mlp_ratio=4.0),
}


def build_model(variant="rafm_translite", **kw):
    if variant not in VARIANTS:
        raise KeyError(f"Unknown RAFM-TransLite variant: {variant}")
    cfg = dict(VARIANTS[variant])
    cfg.update(kw)
    return RAFMTransLite(**cfg)
