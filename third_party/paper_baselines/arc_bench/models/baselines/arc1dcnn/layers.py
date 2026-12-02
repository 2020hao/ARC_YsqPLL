"""Residual 1D CNN based on the published Arc-1DCNN diagram and Table 6.

HFFA mechanics are necessarily an interpretation; the original code is unavailable.
"""
import torch
from torch import nn
import torch.nn.functional as F


class HighFrequencyFeatureAttention(nn.Module):
    def __init__(self, channels, fft_size=2000, suppression_ratio=0.02, reduction=16):
        super().__init__()
        self.fft_size = fft_size
        self.low_bins = max(1, round((fft_size // 2 + 1) * suppression_ratio))
        hidden = max(1, channels // reduction)
        # Paper does not specify channel grouping. Depthwise gates avoid an
        # unreported C-by-C expansion while retaining a learnable 1x1 filter.
        self.low_gate = nn.Conv1d(channels, channels, 1, groups=channels)
        self.frequency_gate = nn.Sequential(nn.Conv1d(channels, hidden, 1), nn.ReLU(),
                                            nn.Conv1d(hidden, channels, 1), nn.Sigmoid())
        self.channel_gate = nn.Sequential(nn.Conv1d(channels, hidden, 1), nn.ReLU(),
                                          nn.Conv1d(hidden, channels, 1), nn.Sigmoid())
        self.spatial_gate = nn.Sequential(nn.Conv1d(1, 1, 1), nn.ReLU(),
                                          nn.Conv1d(1, 1, 1), nn.Sigmoid())

    def forward(self, x):
        length=x.shape[-1]
        spectrum=torch.fft.rfft(x, n=self.fft_size, dim=-1, norm='ortho')
        mag=spectrum.abs()
        # Suppress only the first 2% of nonnegative frequency bins with learned weights.
        low=torch.sigmoid(self.low_gate(mag[..., :self.low_bins]))
        mask=torch.cat((low, torch.ones_like(mag[..., self.low_bins:])), dim=-1)
        filtered=torch.fft.irfft(spectrum*mask, n=self.fft_size, dim=-1, norm='ortho')[..., :length]
        # The paper describes a second FFT and 1x1 reduction/expansion but does not
        # specify its complex handling or spectral-to-temporal mapping.
        spectrum2=torch.fft.rfft(filtered, n=length, dim=-1, norm='ortho').abs()
        spectrum2=F.interpolate(spectrum2, size=length, mode='linear', align_corners=False)
        intermediate=x*self.frequency_gate(spectrum2)
        channel=self.channel_gate(intermediate.amax(dim=-1, keepdim=True))
        spatial=self.spatial_gate(intermediate.mean(dim=1, keepdim=True))
        return intermediate*channel*spatial


class Bottleneck(nn.Module):
    def __init__(self, in_channels, inner_channels, out_channels, stride):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(in_channels,inner_channels,1,bias=False),nn.BatchNorm1d(inner_channels),nn.ReLU(),
                                nn.Conv1d(inner_channels,inner_channels,3,stride=stride,padding=1,bias=False),nn.BatchNorm1d(inner_channels),nn.ReLU(),
                                nn.Conv1d(inner_channels,out_channels,1,bias=False),nn.BatchNorm1d(out_channels))
        self.attention=HighFrequencyFeatureAttention(out_channels)
        self.shortcut=(nn.Identity() if stride==1 and in_channels==out_channels else
                       nn.Sequential(nn.Conv1d(in_channels,out_channels,1,stride=stride,bias=False), nn.BatchNorm1d(out_channels)))
        self.relu=nn.ReLU()

    def forward(self,x):
        z=self.conv(x)
        return self.relu(self.shortcut(x)+self.attention(z))


class ChannelLayerNorm(nn.Module):
    """LayerNorm across channels at each time point; axis is unspecified in paper."""
    def __init__(self, channels):
        super().__init__()
        self.norm=nn.LayerNorm(channels)

    def forward(self,x):
        return self.norm(x.transpose(1,2)).transpose(1,2)


class Arc1DCNNBinary(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv1d(1,32,7,stride=2,padding=3),ChannelLayerNorm(32),nn.ReLU(),
                                nn.Conv1d(32,64,7,padding=3),ChannelLayerNorm(64),nn.ReLU(),
                                nn.Conv1d(64,64,7,padding=3),ChannelLayerNorm(64),nn.ReLU(),
                                nn.MaxPool1d(3,stride=2,padding=1))
        self.stage2=nn.Sequential(Bottleneck(64,32,128,1),Bottleneck(128,32,128,1))
        self.stage3=nn.Sequential(Bottleneck(128,64,256,2),Bottleneck(256,64,256,1))
        self.stage4=nn.Sequential(Bottleneck(256,128,512,2),Bottleneck(512,128,512,1))
        self.pool=nn.AdaptiveAvgPool1d(1)
        self.head=nn.Linear(512,2)
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module,(nn.Conv1d,nn.Linear)):
            nn.init.kaiming_normal_(module.weight,mode='fan_out',nonlinearity='relu')
            if module.bias is not None: nn.init.zeros_(module.bias)

    def forward(self,x):
        if x.ndim!=3 or x.shape[1:]!=(1,2000): raise ValueError(f'expected [batch,1,2000], got {tuple(x.shape)}')
        x=self.stem(x);x=self.stage2(x);x=self.stage3(x);x=self.stage4(x)
        return self.head(self.pool(x).flatten(1))
