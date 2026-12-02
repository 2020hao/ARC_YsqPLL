import torch
from torch import nn
from torch.nn import functional as F
from arc_model.implementations.dynamic_state_net.network import DynamicStateNet


class SingleCycle(DynamicStateNet):
    def forward(self, x, mask, return_activity=False, *, summary=None):
        x = x.clone()
        x[:, :-1] = 0
        x[:, -1, 3:] = 0
        mask = mask.clone()
        mask[:, :-1] = 0
        return super().forward(x, mask, return_activity, summary=x.new_zeros((len(x), 36)))


class NoSummary(DynamicStateNet):
    def __init__(self):
        super().__init__("maxpool_dynamic")
        original = self.readout_hidden
        self.readout_hidden = nn.Linear(128, 32)
        with torch.no_grad():
            self.readout_hidden.weight.copy_(original.weight[:, :128])
            self.readout_hidden.bias.copy_(original.bias)

    def _normalized_summary(self, x, mask, summary):
        return None, x.new_empty((len(x), 0))


class NonSpiking(DynamicStateNet):
    def __init__(self, mode):
        super().__init__("maxpool_dynamic")
        self.mode = mode
        del self.threshold_raw, self.leak_logit
        if mode == "gru":
            self.gru = nn.GRU(16, 16, batch_first=True)
        if mode == "tcn":
            self.dw_time1 = nn.Conv1d(16, 16, 3, groups=16, bias=False)
            self.dw_time2 = nn.Conv1d(16, 16, 3, groups=16, dilation=2, bias=False)
            self.pw_time = nn.Conv1d(16, 16, 1, bias=False)
            self.bn_time = nn.BatchNorm1d(16)

    def forward(self, x, mask, return_activity=False, *, summary=None):
        n = len(x)
        z = (x * mask[:, :, None, None]).reshape(-1, 5, 64)
        z = F.gelu(self.n1(self.c1(z)))
        z = F.max_pool1d(F.gelu(self.n2(self.pw1(self.dw1(z)))), 4)
        z = F.max_pool1d(F.gelu(self.n3(self.pw2(self.dw2(z)))), 2)
        z = z + F.gelu(
            self.ms_norm(self.ms_fuse(torch.cat([conv(z) for conv in self.multiscale], dim=1)))
        )
        current = self.n4(self.input_map(z)).reshape(n, 9, 16, 8) * mask[:, :, None, None]
        if self.mode == "avgpool":
            rep = current.sum(1) / mask.sum(1).clamp_min(1)[:, None, None]
        elif self.mode == "gru":
            seq = current.permute(0, 3, 1, 2).reshape(n * 8, 9, 16)
            rep = self.gru(seq)[0][:, -1].reshape(n, 8, 16).transpose(1, 2)
        else:
            seq = current.permute(0, 3, 2, 1).reshape(n * 8, 16, 9)
            h = F.gelu(self.dw_time1(F.pad(seq, (2, 0))))
            h = F.gelu(self.dw_time2(F.pad(h, (4, 0))))
            rep = (
                (seq + F.gelu(self.bn_time(self.pw_time(h))))[:, :, -1]
                .reshape(n, 8, 16)
                .transpose(1, 2)
            )
        _, s = self._normalized_summary(x, mask, summary)
        w = self.readout_hidden
        h = F.linear(rep.reshape(n, 128), w.weight[:, :128].contiguous(), w.bias) + F.linear(
            s, w.weight[:, 128:]
        )
        logit = self.readout(F.gelu(self.readout_norm(h))).flatten()
        return (logit, x.new_zeros(())) if return_activity else logit


def make_model(arm):
    if arm == "no_summary":
        return NoSummary()
    if arm == "single":
        return SingleCycle("maxpool_dynamic")
    if arm in ("gru", "tcn", "avgpool"):
        return NonSpiking(arm)
    return DynamicStateNet("maxpool_dynamic")
