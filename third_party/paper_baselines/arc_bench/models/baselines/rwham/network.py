"""Fig. 6/7 literal 4 RB blocks, two BAM-weighted convolutions per block."""
import torch
from torch import nn

class BAM(nn.Module):
    def __init__(self, channels):
        super().__init__(); mid=channels//16
        self.channel=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(channels,mid),nn.ReLU(inplace=True),nn.Linear(mid,channels),nn.BatchNorm1d(channels))
        self.spatial=nn.Sequential(nn.Conv2d(channels,mid,1,bias=False),nn.BatchNorm2d(mid),nn.ReLU(inplace=True),
            nn.Conv2d(mid,mid,3,padding=4,dilation=4,bias=False),nn.BatchNorm2d(mid),nn.ReLU(inplace=True),
            nn.Conv2d(mid,mid,3,padding=4,dilation=4,bias=False),nn.BatchNorm2d(mid),nn.ReLU(inplace=True),
            nn.Conv2d(mid,1,1,bias=False),nn.BatchNorm2d(1))
    def forward(self,x):
        c=self.channel(x)[:,:,None,None];s=self.spatial(x)
        return x+x*torch.sigmoid(c+s)

class RBBlock(nn.Module):
    def __init__(self,cin,cout,stride):
        super().__init__()
        self.conv1=nn.Conv2d(cin,cout,3,stride,1,bias=False);self.bn1=nn.BatchNorm2d(cout);self.bam1=BAM(cout)
        self.conv2=nn.Conv2d(cout,cout,3,1,1,bias=False);self.bn2=nn.BatchNorm2d(cout);self.bam2=BAM(cout)
        self.relu=nn.ReLU(inplace=True)
        self.skip=nn.Sequential(nn.Conv2d(cin,cout,1,stride,bias=False),nn.BatchNorm2d(cout)) if cin!=cout or stride!=1 else nn.Identity()
    def forward(self,x):
        y=self.bam1(self.relu(self.bn1(self.conv1(x))));y=self.bam2(self.relu(self.bn2(self.conv2(y))))
        return y+self.skip(x)

class RWHAM(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(3,64,7,2,3,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True),nn.MaxPool2d(3,2,1))
        self.blocks=nn.Sequential(RBBlock(64,64,1),RBBlock(64,128,2),RBBlock(128,256,2),RBBlock(256,512,2))
        self.pool=nn.AdaptiveAvgPool2d(1);self.fc=nn.Linear(512,2)
        for m in self.modules():
            if isinstance(m,nn.Conv2d):nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
            elif isinstance(m,(nn.BatchNorm1d,nn.BatchNorm2d)):nn.init.ones_(m.weight);nn.init.zeros_(m.bias)
    def forward(self,x):return self.fc(torch.flatten(self.pool(self.blocks(self.stem(x))),1))
