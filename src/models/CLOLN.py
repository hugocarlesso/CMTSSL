"""Implementation adapted from C. Li, B. Rasti, X. Tang, P. Duan, J. Li and Y. Peng, "Channel-Layer-Oriented Lightweight Spectral–Spatial Network for Hyperspectral Image Classification," in IEEE Transactions on Geoscience and Remote Sensing, vol. 62, pp. 1-14, 2024, Art no. 5504214, doi: 10.1109/TGRS.2024.3350055.

https://github.com/AchunLee/CLOLN_TGRS
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import weight_init


class SELayer(nn.Module):

    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        out = channel // reduction
        if out == 0:
            out = 1
        self.fc = nn.Sequential(
            nn.Linear(channel, out, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(out, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class COS2M(nn.Module):
    def __init__(self, input_channels, reduction_N=16):
        super(COS2M, self).__init__()
        self.point_wise = nn.Conv2d(
            input_channels, reduction_N, kernel_size=1, padding=0, bias=False
        )
        self.depth_wise = nn.Conv2d(
            reduction_N,
            reduction_N,
            kernel_size=3,
            padding=1,
            groups=reduction_N,
            bias=False,
        )
        self.conv3D = nn.Conv3d(
            in_channels=1,
            out_channels=1,
            kernel_size=(1, 1, 3),
            padding=(0, 0, 1),
            stride=(1, 1, 1),
            bias=False,
        )
        self.bn = nn.BatchNorm2d(reduction_N)
        self.relu = nn.ReLU()

    def forward(self, x):
        x_1 = self.point_wise(x)
        x_2 = self.depth_wise(x_1)
        # DSC
        x_3 = x_1.unsqueeze(1)
        x_3 = self.conv3D(x_3)
        x_3 = x_3.squeeze(1)

        x = torch.cat((x_2, x_3), dim=1)

        return x


class NPAF(nn.ReLU):
    def __init__(self, dim, act_num=1):
        super(NPAF, self).__init__()
        self.act_num = act_num
        self.dim = dim
        self.weight = torch.nn.Parameter(
            torch.randn(dim, 1, act_num * 2 + 1, act_num * 2 + 1)
        )
        self.bias = None
        self.bn = nn.BatchNorm2d(dim, eps=1e-6)
        weight_init.trunc_normal_(self.weight, std=0.02)

    def forward(self, x):
        return self.bn(
            torch.nn.functional.conv2d(
                super(NPAF, self).forward(x),
                self.weight,
                padding=self.act_num,
                groups=self.dim,
            )
        )


class BaseNet(nn.Module):

    def __init__(self, input_channels, n_classes, dropout=False):
        super(BaseNet, self).__init__()
        self.use_dropout = dropout
        if dropout:
            self.dropout = nn.Dropout(p=0.4)

        self.lwm = COS2M(input_channels)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU()
        self.act1 = NPAF(32)

        self.lwm2 = COS2M(32)
        self.bn2 = nn.BatchNorm2d(32)
        self.se0 = SELayer(32)

        self.conv3 = nn.Conv2d(32, 16, kernel_size=1, stride=1, padding=0, bias=False)
        self.mask3 = nn.Conv2d(32, 16, kernel_size=1, stride=1, padding=0, bias=False)
        #         self.mask3.weight.data = torch.ones(self.mask3.weight.size())
        self.bn3 = nn.BatchNorm2d(16)
        self.act2 = NPAF(16)
        self.se1 = SELayer(16)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(16, n_classes, bias=False)

    def forward(self, x):

        x1 = self.lwm(x)
        x1 = self.bn1(x1)
        x1 = self.relu(x1)

        x2 = self.lwm2(x1)
        x2 = self.bn2(x2)
        x2 = self.act1(x2)
        x2 = self.se0(x2)

        x3 = self.conv3(x2)
        x3 = self.bn3(x3)
        x3 = self.act2(x3)
        x3 = self.se1(x3)
        if self.use_dropout:
            x3 = self.dropout(x3)

        x3 = self.avgpool(x3)
        x3 = x3.view(x3.size(0), -1)
        x3 = self.fc1(x3)

        return x3


class BaseNetEncoder(nn.Module):
    def __init__(self, input_channels):
        super(BaseNetEncoder, self).__init__()
        self.lwm = COS2M(input_channels)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU()
        self.act1 = NPAF(32)

        self.lwm2 = COS2M(32)
        self.bn2 = nn.BatchNorm2d(32)
        self.se0 = SELayer(32)

        self.conv3 = nn.Conv2d(32, 16, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(16)
        self.act2 = NPAF(16)
        self.se1 = SELayer(16)

    def forward(self, x):
        x1 = self.lwm(x)
        x1 = self.bn1(x1)
        x1 = self.relu(x1)

        x2 = self.lwm2(x1)
        x2 = self.bn2(x2)
        x2 = self.act1(x2)
        x2 = self.se0(x2)

        x3 = self.conv3(x2)
        x3 = self.bn3(x3)
        x3 = self.act2(x3)
        x3 = self.se1(x3)

        return x3  # (B, 16, H, W)


class BaseNetDecoderClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, num_classes, bias=False)

    def forward(self, x):
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class BaseNet2DPixelClassification(nn.Module):
    def __init__(self, input_channels, num_classes):
        super().__init__()
        self.encoder = BaseNetEncoder(input_channels)
        self.decoder = BaseNetDecoderClassifier(num_classes)

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


class ReconstructionHead(nn.Module):
    """
    Reconstruction head to upsample the encoder output back to the original input size.
    """

    def __init__(self, in_channels, out_channels):
        super(ReconstructionHead, self).__init__()
        self.upsample_layers = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels, 64, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(
                64, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
        )

    def forward(self, x, input_shape=None):
        x = self.upsample_layers(x)
        if input_shape is not None:
            # Resize to match original input height & width exactly
            x = F.interpolate(
                x, size=input_shape[-2:], mode="bilinear", align_corners=False
            )
        return x


class JigsawHead(nn.Module):
    def __init__(self, encoder, num_spatial_patches, num_spectral_patches, input_shape):
        super().__init__()
        self.num_spatial_patches = num_spatial_patches
        self.num_spectral_patches = num_spectral_patches
        self.hidden_dim = 192
        self.last_hidden_dim = 64

        # On infère la dimension de sortie de l'encodeur avec un dummy pass
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)  # ex: (112, 16, 16)
            feat = encoder(dummy)  # [1, C, H, W]
            feature_dim = feat.numel() // feat.size(0)  # C*H*W

        self.shared_layer = nn.Sequential(
            nn.Linear(feature_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.last_hidden_dim),
            nn.ReLU(),
        )
        self.classifier_1 = nn.Linear(self.last_hidden_dim, num_spatial_patches**2)
        self.classifier_2 = nn.Linear(self.last_hidden_dim, num_spectral_patches**2)

    def forward(self, x):
        if x.dim() > 2:
            x = torch.flatten(x, 1)
        x = self.shared_layer(x)
        spatial_out = self.classifier_1(x).view(
            -1, self.num_spatial_patches, self.num_spatial_patches
        )
        spectral_out = self.classifier_2(x).view(
            -1, self.num_spectral_patches, self.num_spectral_patches
        )
        return spatial_out, spectral_out


class BaseNetReconstruction(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.encoder = BaseNetEncoder(input_channels)
        self.reconstruction_head = ReconstructionHead(
            in_channels=16, out_channels=input_channels
        )

    def forward(self, x):
        input_shape = x.shape  # (B, C, H, W)
        x_encoded = self.encoder(x)
        x_reconstructed = self.reconstruction_head(x_encoded, input_shape=input_shape)
        return x_reconstructed


class BaseNetJigsaw(nn.Module):
    def __init__(
        self, input_channels, tile_size, num_spatial_patches, num_spectral_patches
    ):
        super().__init__()
        self.encoder = BaseNetEncoder(input_channels)
        self.jigsaw_head = JigsawHead(
            encoder=self.encoder,
            num_spatial_patches=num_spatial_patches,
            num_spectral_patches=num_spectral_patches,
            input_shape=(input_channels, tile_size, tile_size),
        )

    def forward(self, x):
        x_encoded = self.encoder(x)
        x_flattened = x_encoded.view(x_encoded.size(0), -1)
        return self.jigsaw_head(x_flattened)


class BaseNetMixed(nn.Module):
    def __init__(
        self, input_channels, tile_size, num_spatial_patches, num_spectral_patches
    ):
        super().__init__()
        self.encoder = BaseNetEncoder(input_channels)
        self.reconstruction_head = ReconstructionHead(
            in_channels=16, out_channels=input_channels
        )
        self.jigsaw_head = JigsawHead(
            encoder=self.encoder,
            num_spatial_patches=num_spatial_patches,
            num_spectral_patches=num_spectral_patches,
            input_shape=(input_channels, tile_size, tile_size),
        )

    def forward(self, x):
        input_shape = x.shape  # (B, C, H, W)
        x_encoded = self.encoder(x)
        x_reconstructed = self.reconstruction_head(x_encoded, input_shape=input_shape)
        x_flattened = x_encoded.view(x_encoded.size(0), -1)
        spatial_out, spectral_out = self.jigsaw_head(x_flattened)
        return spatial_out, spectral_out, x_reconstructed


if __name__ == "__main__":
    import torch
    from torchsummary import summary
    from thop import profile

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Initialize the model
    in_channels = 270
    num_classes = 16

    model = BaseNet2DPixelClassification(
        input_channels=in_channels, num_classes=num_classes
    ).to(device)
    summary(model, input_size=(in_channels, 16, 16))
    # Compute FLOPS using thop
    try:
        dummy_input = torch.randn(1, in_channels, 16, 16).to(device)
        flops, params = profile(model, inputs=(dummy_input,))
        print(f"FLOPS: {flops:,}")
        print(f"Parameters: {params:,}")
    except ImportError:
        print("Install 'thop' to compute FLOPS: pip install thop")
    print(f"shape output = {model(torch.ones(1,102,16,16).to(device))}")
