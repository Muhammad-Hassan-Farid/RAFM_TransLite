"""Building blocks of RAFM-TransLite.

Notation follows the paper:
    l^{3x3}(x) = ReLU(BN(Conv3x3(x)))          -> ConvUnit
    FMB                                        -> FocalModulation
    RAFM  (Sec. 3.3, Eq. 10-13)                -> RAFM
    FMTB  (Sec. 3.5, Eq. 15-18, Fig. 3b)       -> FMTB (W-FM block + SW-FM block)

Choices the paper leaves open are marked with "ASSUMPTION".
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Basic units
# --------------------------------------------------------------------------- #
class ConvUnit(nn.Module):
    """l^{n x n}(x) = ReLU(BN(Conv(x)))  (Eq. 1)."""

    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class ConvBN(nn.Module):
    """BN(Conv3x3(x)) without activation (used inside Eq. 5 and Eq. 8)."""

    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return self.bn(self.conv(x))


class LayerNorm2d(nn.Module):
    """LayerNorm over the channel dimension of an NCHW tensor."""

    def __init__(self, dim):
        super().__init__()
        self.ln = nn.LayerNorm(dim)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


# --------------------------------------------------------------------------- #
# Focal Modulation Block (Fig. 2b) -- FocalNet-style, channel-first
# --------------------------------------------------------------------------- #
class FocalModulation(nn.Module):
    """Focal modulation (Yang et al., FocalNets) as drawn in Fig. 2b.

    Input --Linear--> [Query | Value(context) | Gates]
    Context aggregation: L depth-wise conv levels (growing kernels) + 1 global level,
    each weighted by its gate and summed.
    Modulator = Linear(aggregated context);  Output = Proj(Query * Modulator).

    CONFIGURATION CHOICE: focal_level=2 (Fig. 2b shows l=1, l=2), kernels 3 and 5, GELU;
    the paper does not give the numeric settings, so verify before claiming exact reproducibility.
    """

    def __init__(self, dim, focal_level=2, focal_window=3, focal_factor=2):
        super().__init__()
        self.dim = dim
        self.focal_level = focal_level
        self.f = nn.Conv2d(dim, 2 * dim + focal_level + 1, 1)  # q, ctx, gates
        self.h = nn.Conv2d(dim, dim, 1)                         # modulator
        self.proj = nn.Conv2d(dim, dim, 1)
        self.levels = nn.ModuleList()
        for l in range(focal_level):
            k = focal_factor * l + focal_window
            self.levels.append(nn.Sequential(
                nn.Conv2d(dim, dim, k, padding=k // 2, groups=dim, bias=False),
                nn.GELU()))

    def forward(self, x):
        q, ctx, gates = torch.split(self.f(x), [self.dim, self.dim, self.focal_level + 1], 1)
        ctx_all = 0
        for l, layer in enumerate(self.levels):
            ctx = layer(ctx)
            ctx_all = ctx_all + ctx * gates[:, l:l + 1]
        ctx_global = F.gelu(ctx.mean((2, 3), keepdim=True))
        ctx_all = ctx_all + ctx_global * gates[:, self.focal_level:]
        return self.proj(q * self.h(ctx_all))


# --------------------------------------------------------------------------- #
# Region-Aware Focal Modulation (Sec. 3.3, Fig. 2a)
# --------------------------------------------------------------------------- #
class RAFM(nn.Module):
    """Paper-aligned RAFM skip refinement, Eqs. 10--13.

    Eq. 10: x_r = ReLU(BN(Conv3x3(x))).
    Eq. 11: I1 = MP(MP(x_r)).  Shape-preserving 3x3 max-pooling, stride 1,
            padding 1 is explicitly chosen because the paper does not fix
            the pooling stride/padding (and elementwise Eq. 13 requires HxW).
    Eq. 12: I2 = GAP(x_r), broadcast per channel.
    Eq. 13: y = FMB(x_r) * I1 * I2 * x.

    The original uploaded PyTorch code instead used learned 1x1 global
    max/avg gates and extra sigmoid activations.  Those operations were
    not specified by the manuscript equations and have been removed here.
    The RAAM branch is an auxiliary *illustrative* attention comparator;
    its exact historical implementation is not available in the paper.
    """

    def __init__(self, dim, use_fmb=True, focal_level=2, region_kernel=3,
                 focal_window=3, focal_factor=2, use_region=True,
                 use_global=True, use_local=True, region_passes=2,
                 region_pool="max"):
        super().__init__()
        if region_kernel % 2 != 1 or region_kernel < 1:
            raise ValueError('region_kernel must be a positive odd number')
        if region_pool not in ("max", "avg"):
            raise ValueError("region_pool must be max or avg")
        if region_passes < 0:
            raise ValueError("region_passes must be nonnegative")
        self.xr = ConvUnit(dim, dim, 3) if use_local else nn.Identity()
        self.region_kernel = region_kernel
        self.use_region = bool(use_region)
        self.use_global = bool(use_global)
        self.region_passes = int(region_passes)
        self.region_pool = region_pool
        self.spatial = (FocalModulation(dim, focal_level=focal_level,
                                        focal_window=focal_window, focal_factor=focal_factor)
                        if use_fmb else nn.Conv2d(dim, 1, 1))

    def forward(self, x):
        xr = self.xr(x)
        k = self.region_kernel
        # A component removal replaces its multiplicative factor with 1.
        # This preserves the full model's exact forward behavior by default.
        regional = xr
        if self.use_region:
            for _ in range(self.region_passes):
                if self.region_pool == "max":
                    regional = F.max_pool2d(regional, kernel_size=k, stride=1, padding=k // 2)
                else:
                    regional = F.avg_pool2d(regional, kernel_size=k, stride=1,
                                            padding=k // 2, count_include_pad=False)
        else:
            regional = 1.0
        global_avg = F.adaptive_avg_pool2d(xr, output_size=1) if self.use_global else 1.0
        focal = self.spatial(xr)
        return focal * regional * global_avg * x


# --------------------------------------------------------------------------- #
# Window helpers
# --------------------------------------------------------------------------- #
def window_partition(x, ws):
    """(B, C, H, W) -> (B*nW, C, ws, ws)"""
    B, C, H, W = x.shape
    x = x.view(B, C, H // ws, ws, W // ws, ws).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(-1, C, ws, ws)


def window_reverse(w, ws, B, H, W):
    """(B*nW, C, ws, ws) -> (B, C, H, W)"""
    C = w.shape[1]
    x = w.view(B, H // ws, W // ws, C, ws, ws).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(B, C, H, W)


class Mlp(nn.Module):
    def __init__(self, dim, ratio=2.0):
        super().__init__()
        hid = int(dim * ratio)
        self.net = nn.Sequential(nn.Conv2d(dim, hid, 1), nn.GELU(), nn.Conv2d(hid, dim, 1))

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------------- #
# Swin-style block with focal modulation (Fig. 3b): W-FM / SW-FM
# --------------------------------------------------------------------------- #
class SwinFMBlock(nn.Module):
    """x = x + FM_window(LN(x));  x = x + MLP(LN(x))     (Fig. 3b, Eq. 16-18).

    Focal modulation is applied inside non-overlapping windows; with shift>0 the map is
    cyclically shifted first (SW-FM), as in Swin. ASSUMPTION: no attention-style mask is
    needed because modulation has no token-pair scores; the zero-padded depth-wise convs
    already stay inside each window.
    """

    def __init__(self, dim, window=8, shift=0, mlp_ratio=2.0, focal_level=2,
                 focal_window=3, focal_factor=2):
        super().__init__()
        self.window, self.shift = window, shift
        self.norm1, self.norm2 = LayerNorm2d(dim), LayerNorm2d(dim)
        self.fm = FocalModulation(dim, focal_level, focal_window, focal_factor)
        self.mlp = Mlp(dim, mlp_ratio)

    def forward(self, x):
        B, C, H, W = x.shape
        ws = min(self.window, H, W)
        y = self.norm1(x)
        if self.shift:
            y = torch.roll(y, (-self.shift, -self.shift), (2, 3))
        y = window_reverse(self.fm(window_partition(y, ws)), ws, B, H, W)
        if self.shift:
            y = torch.roll(y, (self.shift, self.shift), (2, 3))
        x = x + y
        return x + self.mlp(self.norm2(x))


# --------------------------------------------------------------------------- #
# Standard Swin block (W-MSA / SW-MSA) -- only for the ablation (Fig. 3a)
# --------------------------------------------------------------------------- #
class WindowAttention(nn.Module):
    def __init__(self, dim, window, heads):
        super().__init__()
        self.heads, self.scale = heads, (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rpb = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        nn.init.trunc_normal_(self.rpb, std=0.02)
        c = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")).flatten(1)
        rel = (c[:, :, None] - c[:, None, :]).permute(1, 2, 0) + window - 1
        self.register_buffer("rpi", rel[..., 0] * (2 * window - 1) + rel[..., 1], persistent=False)

    def forward(self, x, mask=None):  # x: (B_, N, C)
        B_, N, C = x.shape
        q, k, v = self.qkv(x).view(B_, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn + self.rpb[self.rpi.view(-1)].view(N, N, -1).permute(2, 0, 1)[None]
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.heads, N, N) + mask[None, :, None]
            attn = attn.view(-1, self.heads, N, N)
        x = (attn.softmax(-1) @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj(x)


class SwinMSABlock(nn.Module):
    def __init__(self, dim, window=8, shift=0, mlp_ratio=2.0, heads=4):
        super().__init__()
        self.window, self.shift = window, shift
        self.norm1, self.norm2 = LayerNorm2d(dim), LayerNorm2d(dim)
        self.attn = WindowAttention(dim, window, heads)
        self.mlp = Mlp(dim, mlp_ratio)

    def _mask(self, H, W, device):
        ws, s = self.window, self.shift
        img = torch.zeros(1, 1, H, W, device=device)
        cnt = 0
        for h in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
            for w in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
                img[:, :, h, w] = cnt
                cnt += 1
        m = window_partition(img, ws).flatten(1)  # (nW, N)
        m = m[:, None, :] - m[:, :, None]
        return m.masked_fill(m != 0, -100.0).masked_fill(m == 0, 0.0)

    def forward(self, x):
        B, C, H, W = x.shape
        ws = self.window
        y = self.norm1(x)
        mask = None
        if self.shift:
            y = torch.roll(y, (-self.shift, -self.shift), (2, 3))
            mask = self._mask(H, W, x.device)
        w = window_partition(y, ws).flatten(2).transpose(1, 2)        # (B*nW, N, C)
        w = self.attn(w, mask).transpose(1, 2).reshape(-1, C, ws, ws)
        y = window_reverse(w, ws, B, H, W)
        if self.shift:
            y = torch.roll(y, (self.shift, self.shift), (2, 3))
        x = x + y
        return x + self.mlp(self.norm2(x))


class FMTB(nn.Module):
    """Bottleneck: a W-block followed by an SW-block (Fig. 3).

    kind="fm"  -> Swin-style focal modulation (the proposed FMTB)
    kind="msa" -> standard Swin transformer (ablation)
    """

    def __init__(self, dim, window=8, kind="fm", depth=2, mlp_ratio=2.0,
                 heads=4, focal_level=2, focal_window=3, focal_factor=2,
                 shifted_windows=True):
        super().__init__()
        blocks = []
        for i in range(depth):
            shift = 0 if not shifted_windows or i % 2 == 0 else window // 2
            if kind == "fm":
                blocks.append(SwinFMBlock(dim, window, shift, mlp_ratio, focal_level,
                                          focal_window, focal_factor))
            elif kind == "msa":
                blocks.append(SwinMSABlock(dim, window, shift, mlp_ratio, heads))
            else:
                raise ValueError(kind)
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(x)
