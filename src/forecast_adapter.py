"""Battery single-target adapters around pinned Time-Series-Library sources.

Channel-independent backbones use a learned linear channel readout, initialized
to select SOH. This is an explicit multivariate-to-SOH adaptation, not an exact
replication of a published multivariate evaluation setting. TiDE receives only
past HIs as covariates; unknown future HIs are zero in training-scaled units.
"""

import importlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "_tools/tslib_twenty_benchmark"


def activate_sources():
    # This runner is independent of TimeBridge's own `layers` package.
    if "layers" in sys.modules:
        actual = Path(sys.modules["layers"].__file__).resolve()
        if SOURCE_ROOT.resolve() not in actual.parents:
            raise RuntimeError("Another layers package was imported; start a fresh benchmark process")
    sys.path.insert(0, str(SOURCE_ROOT))


def configuration(name, history, horizon, channels):
    return SimpleNamespace(
        task_name="long_term_forecast", seq_len=history, label_len=history//2,
        pred_len=horizon, enc_in=channels, dec_in=channels, c_out=channels,
        d_model=64, d_ff=128, n_heads=4, e_layers=2, d_layers=1,
        dropout=.1, activation="gelu", embed="timeF", freq="h", factor=3,
        moving_avg=9, top_k=3, num_kernels=3, individual=False,
        channel_independence="0" if name == "FreTS" else 0, down_sampling_layers=2,
        down_sampling_window=2, down_sampling_method="avg",
        decomp_method="moving_avg", use_norm=1, output_attention=False,
        features="MS" if name == "TimeXer" else "M", patch_len=8,
        seg_len=math.gcd(8, math.gcd(history, horizon)), use_future_temporal_feature=False)


class RecentAdapter(nn.Module):
    def __init__(self, name, history, horizon, channels):
        super().__init__()
        activate_sources()
        module = importlib.import_module(f"models.{name}")
        config = configuration(name, history, horizon, channels)
        self.name, self.horizon, self.channels = name, horizon, channels
        self.config = vars(config)
        self.backbone = (module.Model(config, patch_len=8, stride=4)
                         if name == "PatchTST" else module.Model(config))
        if name == "TiDE":
            # TSL TiDE normally uses calendar covariates. Replace that encoder's
            # input width with the ten observed HIs; no future HIs are supplied.
            self.backbone.feature_dim = channels - 1
            self.backbone.feature_encoder = module.ResBlock(
                channels-1, config.d_model, self.backbone.feature_encode_dim, config.dropout)
        self.readout = nn.Linear(channels, 1, bias=False)
        nn.init.zeros_(self.readout.weight)
        with torch.no_grad():
            self.readout.weight[0, -1] = 1.

    def forward(self, x):
        if self.name == "TiDE":
            covariates = torch.cat((x[:, :, :-1], x.new_zeros(
                x.shape[0], self.horizon, self.channels-1)), dim=1)
            prediction = self.backbone.forecast(x[:, :, -1], None, None, covariates)
            return prediction
        output = self.backbone(x, None, None, None)
        if isinstance(output, tuple):
            output = output[0]
        output = output[:, -self.horizon:]
        if output.shape[-1] == 1:
            return output.squeeze(-1)
        return self.readout(output).squeeze(-1)


def build_recent(name, history, horizon, channels=11):
    if history < 16 or history % 8:
        raise ValueError("Recent-model comparison requires history >=16 and divisible by 8")
    return RecentAdapter(name, history, horizon, channels)
