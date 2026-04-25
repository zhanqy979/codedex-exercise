import torch
from torch import nn


class DeepRX(nn.Module):
    def __init__(self, in_channel, out_channel, stride=1, n_chan=64):
        super(DeepRX, self).__init__()

        self.conv1 = nn.Conv2d(in_channel, n_chan, kernel_size=3, dilation = (1 ,1),
                               #                               stride=stride,
                               padding=1, bias=False)
        # self.bn1 = nn.BatchNorm2d(n_chan)

        self.rs1 = nn.Sequential(
            nn.BatchNorm2d(n_chan),
            nn.ReLU(),
            nn.Conv2d(n_chan, n_chan ,kernel_size=3 ,padding=1, dilation=(1 ,1), groups = n_chan),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
            nn.BatchNorm2d(n_chan),
            nn.ReLU(),
            nn.Conv2d(n_chan, n_chan ,kernel_size=3 ,padding=1 ,dilation=(1 ,1), groups = n_chan),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
        )

        self.rs2 = nn.Sequential(
            nn.BatchNorm2d(n_chan),
            nn.ReLU(),
            nn.Conv2d(n_chan, n_chan ,kernel_size=3 ,padding=1, dilation=(1 ,1), groups = n_chan),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
            nn.BatchNorm2d(n_chan),
            nn.ReLU(),

            nn.Conv2d(n_chan, n_chan ,kernel_size=3 ,padding=1 ,dilation=(1 ,1), groups = n_chan),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
        )

        self.downsample_rs3 = nn.Conv2d(n_chan, n_chan*2, kernel_size=1 ,padding=0)
        self.rs3 = nn.Sequential(
            nn.BatchNorm2d(n_chan),
            nn.ReLU(),
            nn.Conv2d(n_chan, n_chan ,kernel_size=3 ,padding=(2 ,3), dilation=(2 ,3), groups = n_chan),
            nn.Conv2d(n_chan, n_chan*2, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan*2, n_chan*2, kernel_size=1 ,padding=0),

            nn.BatchNorm2d(n_chan*2),
            nn.ReLU(),
            nn.Conv2d(n_chan*2, n_chan*2 ,kernel_size=3 ,padding=(2 ,3) ,dilation=(2 ,3), groups = n_chan*2),
            nn.Conv2d(n_chan*2, n_chan*2, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan*2, n_chan*2, kernel_size=1 ,padding=0),
        )

        self.rs4 = nn.Sequential(
            nn.BatchNorm2d(n_chan*2),
            nn.ReLU(),

            nn.Conv2d(n_chan*2, n_chan*2 ,kernel_size=3 ,padding=(2 ,3), dilation=(2 ,3), groups = n_chan*2),
            nn.Conv2d(n_chan*2, n_chan*2, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan*2, n_chan*2, kernel_size=1 ,padding=0),
            nn.BatchNorm2d(n_chan*2),
            nn.ReLU(),

            nn.Conv2d(n_chan*2, n_chan*2 ,kernel_size=3 ,padding=(2 ,3) ,dilation=(2 ,3), groups = n_chan*2),
            nn.Conv2d(n_chan*2, n_chan*2, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan*2, n_chan*2, kernel_size=1 ,padding=0),
        )

        self.downsample_rs5 = nn.Conv2d(n_chan*2, n_chan*4, kernel_size=1 ,padding=0)
        self.rs5 = nn.Sequential(
            nn.BatchNorm2d(n_chan*2),
            nn.ReLU(),

            nn.Conv2d(n_chan*2, n_chan*2 ,kernel_size=3 ,padding=(2 ,3), dilation=(2 ,3), groups = n_chan*2),
            nn.Conv2d(n_chan*2, n_chan*4, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan*4, n_chan*4, kernel_size=1 ,padding=0),
            nn.BatchNorm2d(n_chan*4),
            nn.ReLU(),

            nn.Conv2d(n_chan*4, n_chan*4 ,kernel_size=3 ,padding=(2 ,3) ,dilation=(2 ,3), groups = n_chan*4),
            nn.Conv2d(n_chan*4, n_chan*4, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan*4, n_chan*4, kernel_size=1 ,padding=0),
        )

        self.rs6 = nn.Sequential(
            nn.BatchNorm2d(n_chan*4),
            nn.ReLU(),

            nn.Conv2d(n_chan*4, n_chan*4 ,kernel_size=3 ,padding=(3 ,6), dilation=(3 ,6), groups = n_chan*4),
            nn.Conv2d(n_chan*4, n_chan*4, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan*4, n_chan*4, kernel_size=1 ,padding=0),
            nn.BatchNorm2d(n_chan*4),
            nn.ReLU(),

            nn.Conv2d(n_chan*4, n_chan*4 ,kernel_size=3 ,padding=(3 ,6) ,dilation=(3 ,6), groups = n_chan*4),
            nn.Conv2d(n_chan*4, n_chan*4, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan*4, n_chan*4, kernel_size=1 ,padding=0),
        )

        self.rs7 = nn.Sequential(
            nn.BatchNorm2d(n_chan*4),
            nn.ReLU(),

            nn.Conv2d(n_chan*4, n_chan*4 ,kernel_size=3 ,padding=(2 ,3), dilation=(2 ,3), groups = n_chan*4),
            nn.Conv2d(n_chan*4, n_chan*4, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan*4, n_chan*4, kernel_size=1 ,padding=0),
            nn.BatchNorm2d(n_chan*4),
            nn.ReLU(),

            nn.Conv2d(n_chan*4, n_chan*4 ,kernel_size=3 ,padding=(2 ,3) ,dilation=(2 ,3), groups = n_chan*4),
            nn.Conv2d(n_chan*4, n_chan*4, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan*4, n_chan*4, kernel_size=1 ,padding=0),
        )

        self.downsample_rs8 = nn.Conv2d(n_chan*4, n_chan*2, kernel_size=1 ,padding=0)
        self.rs8 = nn.Sequential(
            nn.BatchNorm2d(n_chan*4),
            nn.ReLU(),

            nn.Conv2d(n_chan*4, n_chan*4 ,kernel_size=3 ,padding=(2 ,3), dilation=(2 ,3), groups = n_chan*2),
            nn.Conv2d(n_chan*4, n_chan*2, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan*2, n_chan*2, kernel_size=1 ,padding=0),
            nn.BatchNorm2d(n_chan*2),
            nn.ReLU(),

            nn.Conv2d(n_chan*2, n_chan*2 ,kernel_size=3 ,padding=(2 ,3) ,dilation=(2 ,3), groups = n_chan*2),
            nn.Conv2d(n_chan*2, n_chan*2, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan*2, n_chan*2, kernel_size=1 ,padding=0),
        )

        self.rs9 = nn.Sequential(
            nn.BatchNorm2d(n_chan*2),
            nn.ReLU(),

            nn.Conv2d(n_chan*2, n_chan*2 ,kernel_size=3 ,padding=(2 ,3), dilation=(2 ,3), groups = n_chan*2),
            nn.Conv2d(n_chan*2, n_chan*2, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan*2, n_chan*2, kernel_size=1 ,padding=0),
            nn.BatchNorm2d(n_chan*2),
            nn.ReLU(),

            nn.Conv2d(n_chan*2, n_chan*2 ,kernel_size=3 ,padding=(2 ,3) ,dilation=(2 ,3), groups = n_chan*2),
            nn.Conv2d(n_chan*2, n_chan*2, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan*2, n_chan*2, kernel_size=1 ,padding=0),
        )

        self.downsample_rs10 = nn.Conv2d(n_chan*2, n_chan, kernel_size=1 ,padding=0)
        self.rs10 = nn.Sequential(
            nn.BatchNorm2d(n_chan*2),
            nn.ReLU(),

            nn.Conv2d(n_chan*2, n_chan*2 ,kernel_size=3 ,padding=1, dilation=(1 ,1), groups = n_chan),
            nn.Conv2d(n_chan*2, n_chan, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
            nn.BatchNorm2d(n_chan),
            nn.ReLU(),

            nn.Conv2d(n_chan, n_chan ,kernel_size=3 ,padding=1 ,dilation=(1 ,1), groups = n_chan),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
        )

        self.rs11 = nn.Sequential(
            nn.BatchNorm2d(n_chan),
            nn.ReLU(),

            nn.Conv2d(n_chan, n_chan ,kernel_size=3 ,padding=1, dilation=(1 ,1), groups = n_chan),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
            nn.BatchNorm2d(n_chan),
            nn.ReLU(),

            nn.Conv2d(n_chan, n_chan ,kernel_size=3 ,padding=1 ,dilation=(1 ,1), groups = n_chan),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
            nn.Conv2d(n_chan, n_chan, kernel_size=1 ,padding=0),
        )

        self.conv_end = nn.Sequential(
            nn.Conv2d(n_chan, out_channel, kernel_size=1, dilation=(1 ,1),
                                  stride=1, padding=0, bias=False),
            nn.Sigmoid())

    def forward(self, x):
        out_conv1 = self.conv1(x)
        out_rs1 = self.rs1(out_conv1)+out_conv1
        out_rs2 = self.rs2(out_rs1)+out_rs1
        out_downsample_rs3 = self.downsample_rs3(out_rs2)
        out_rs3 = self.rs3(out_rs2)+out_downsample_rs3
        out_rs4 = self.rs4(out_rs3)+out_rs3
        out_downsample_rs5 = self.downsample_rs5(out_rs4)
        out_rs5 = self.rs5(out_rs4)+out_downsample_rs5
        out_rs6 = self.rs6(out_rs5)+out_rs5
        out_rs7 = self.rs7(out_rs6)+out_rs6
        out_downsample_rs8 = self.downsample_rs8(out_rs7)
        out_rs8 = self.rs8(out_rs7)+out_downsample_rs8
        out_rs9 = self.rs9(out_rs8)+out_rs8
        out_downsample_rs10 = self.downsample_rs10(out_rs9)
        out_rs10 = self.rs10(out_rs9) + out_downsample_rs10
        out_rs11 = self.rs11(out_rs10) + out_rs10
        out_conv_end = self.conv_end(out_rs11)
        return out_conv_end

"""
    def forward(self, x):
        out_conv1 = self.conv1(x)
        out_rs1 = self.rs1(out_conv1)
        out_rs2 = self.rs2(out_rs1)
        out_downsample_rs3 = self.downsample_rs3(out_rs2)
        out_rs3 = self.rs3(out_rs2)+out_downsample_rs3
        out_rs4 = self.rs4(out_rs3)
        out_downsample_rs5 = self.downsample_rs5(out_rs4)
        out_rs5 = self.rs5(out_rs4)+out_downsample_rs5
        out_rs6 = self.rs6(out_rs5)
        out_rs7 = self.rs7(out_rs6)
        out_downsample_rs8 = self.downsample_rs8(out_rs7)
        out_rs8 = self.rs8(out_rs7)+out_downsample_rs8
        out_rs9 = self.rs9(out_rs8)
        out_downsample_rs10 = self.downsample_rs10(out_rs9)
        out_rs10 = self.rs10(out_rs9) + out_downsample_rs10
        out_rs11 = self.rs11(out_rs10)
        out_conv_end = self.conv_end(out_rs11)
        return out_conv_end
"""




