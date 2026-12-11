"""Pre-registered, reviewer-focused, one-seed ISIC 2017 ablation experiment set.

Each run changes only the listed architectural configuration. The common data split,
optimizer, loss, image size, early stopping, and training seed remain unchanged.
"""
from dataclasses import dataclass, field
from typing import Dict

from rafm.model import VARIANTS

@dataclass(frozen=True)
class Experiment:
    id: str
    family: str
    variant: str
    question: str
    train_overrides: Dict = field(default_factory=dict)

# Six rows from the manuscript's existing architecture ablation (new runs use
# the supplied PyTorch implementation; historical results are not re-used).
MANUSCRIPT_SIX = [
    ("baseline", "Plain encoder-decoder baseline"),
    ("baseline_raam", "RAAM skip refinement without contextual bottleneck"),
    ("baseline_rafm", "RAFM skip refinement without contextual bottleneck"),
    ("raam_swin", "RAAM plus shifted-window attention bottleneck"),
    ("rafm_swin", "RAFM plus shifted-window attention bottleneck"),
    ("rafm_translite", "Proposed RAFM skip refinement plus FMTB bottleneck"),
]

# Six targeted controls addressing novelty, mechanistic attribution, placement,
# and alternative bottleneck criticism in the editor/reviewer reports.
REVIEWER_CONTROLS = [
    ("skip_conv3", "Is ordinary 3x3 skip convolution sufficient versus RAFM?"),
    ("skip_cbam", "Does standard channel-spatial skip attention match RAFM?"),
    ("rafm_no_region", "Does regional context contribute to RAFM?"),
    ("rafm_no_global", "Does global context contribute to RAFM?"),
    ("rafm_dwconv3", "Can a convolutional bottleneck replace FMTB?"),
    ("rafm_deep_only", "Is RAFM at all skip levels more effective than deep-only RAFM?"),
]

def all_experiments():
    experiments = [Experiment(name, family, name, question)
                   for family, entries in (("original_six", MANUSCRIPT_SIX),
                                           ("reviewer_controls", REVIEWER_CONTROLS))
                   for name, question in entries]
    assert len(experiments) == 12 and len({e.id for e in experiments}) == 12
    assert all(e.variant in VARIANTS for e in experiments)
    return experiments

def select_experiments(suite="essential"):
    if suite != "essential":
        raise ValueError("Only the fixed 12-experiment reviewer-essential suite is available")
    return all_experiments()
