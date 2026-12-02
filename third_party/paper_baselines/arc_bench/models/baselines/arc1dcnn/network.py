"""Paper-shaped spectral gates. See AUDIT.md for the unresolved HFFA choices."""
import math

import torch
from torch import nn

from .layers import Arc1DCNNBinary, HighFrequencyFeatureAttention


class PaperSpectrumAttention(HighFrequencyFeatureAttention):
    def __init__(self, channels, length):
        super().__init__(channels)
        self.length = length
        # Evaluate only the zero-padded DFT coefficients changed by the mask.
        phase = (2 * math.pi / self.fft_size *
                 torch.outer(torch.arange(length, dtype=torch.float64),
                             torch.arange(self.low_bins, dtype=torch.float64)))
        analysis = torch.cat((phase.cos(), -phase.sin()), dim=1)
        weights = torch.full((self.low_bins,), 2., dtype=torch.float64)
        weights[0] = 1.  # DC has no distinct conjugate partner.
        synthesis = (analysis * weights.repeat(2)).T / self.fft_size
        self.register_buffer('analysis', analysis.float(), persistent=False)
        self.register_buffer('synthesis', synthesis.contiguous().float(), persistent=False)

    def suppress_low(self, x):
        spectrum = x @ self.analysis
        real, imag = spectrum.chunk(2, dim=-1)
        magnitude = torch.complex(real, imag).abs()
        change = torch.sigmoid(self.low_gate(magnitude)) - 1
        correction = torch.cat((real * change, imag * change), dim=-1) @ self.synthesis
        return x + correction

    def forward(self, x):
        filtered = self.suppress_low(x)
        # A full H-bin FFT matches the paper's H-long weight map without
        # treating interpolated one-sided bin indices as temporal positions.
        magnitude = torch.fft.fft(filtered, dim=-1).abs()
        intermediate = x * self.frequency_gate(magnitude)
        channel = self.channel_gate(intermediate.amax(dim=-1, keepdim=True))
        spatial = self.spatial_gate(intermediate.mean(dim=1, keepdim=True))
        return intermediate * channel * spatial


class AuditedArc1DCNN(Arc1DCNNBinary):
    def __init__(self):
        super().__init__()
        for stage, channels, length in ((self.stage2,128,500), (self.stage3,256,250),
                                        (self.stage4,512,125)):
            for block in stage:
                revised = PaperSpectrumAttention(channels, length)
                revised.load_state_dict(block.attention.state_dict())
                block.attention = revised
