"""Implementation adapted from Justo, J. A., et al. "Sea-land-cloud segmentation in satellite hyperspectral imagery by deep learning." arXiv preprint arXiv:2310.16210 (2023).

https://github.com/NTNU-SmallSat-Lab/s_l_c_segm_hyp_img/
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SeparableConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: str = "same",
    ):
        super(SeparableConv2d, self).__init__()
        # padding: "same" ou "valid"
        pad = kernel_size // 2 if padding == "same" else 0
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class CUNetPPReducedEncoder(nn.Module):
    def __init__(self, input_channels: int, use_padding: bool = True):
        super().__init__()
        pad = "same" if use_padding else 0

        self.conv1 = nn.Conv2d(
            input_channels,
            8,
            kernel_size=3,
            stride=1,
            padding=pad if pad == "same" else 0,
        )
        self.pool1 = nn.MaxPool2d(2, stride=2)

        self.sepconv2 = SeparableConv2d(
            8, 16, kernel_size=3, padding="same" if use_padding else "valid"
        )
        self.pool2 = nn.MaxPool2d(2, stride=2)

    def forward(self, x: torch.Tensor):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)

        x = F.relu(self.sepconv2(x))
        x = self.pool2(x)

        return x


class CUNetPPReducedDecoderClassifier(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.conv1 = nn.Conv2d(16, 24, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)  # (B, 24, 1, 1)
        self.fc = nn.Linear(24, num_classes)  # logits classification

    def forward(self, x: torch.Tensor):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)  # (B, 24)
        x = self.fc(x)  # (B, num_classes)
        return x


class CUNetPP2DReducedPixelClassification(nn.Module):
    def __init__(self, input_channels: int, num_classes: int, use_padding: bool = True):
        super().__init__()
        self.encoder = CUNetPPReducedEncoder(input_channels, use_padding=use_padding)
        self.decoder = CUNetPPReducedDecoderClassifier(num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_encoded = self.encoder(x)
        x_out = self.decoder(x_encoded)
        return x_out


class ReconstructionHead(nn.Module):
    """Reconstruction head to upsample the encoder output back to the original input size."""

    def __init__(self, in_channels, out_channels):
        """ """
        super(ReconstructionHead, self).__init__()

        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels, 64, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(),
            nn.ConvTranspose2d(
                64, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1
            ),  # Final output
        )

    def forward(self, x):
        return self.upsample(x)


class JigsawHead(nn.Module):
    def __init__(self, encoder, num_spatial_patches, num_spectral_patches, input_shape):
        super().__init__()
        self.num_spatial_patches = num_spatial_patches
        self.num_spectral_patches = num_spectral_patches
        self.hidden_dim = 192
        self.last_hidden_dim = 64

        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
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


class CUNetPPReducedReconstruction(nn.Module):
    def __init__(self, input_channels: int):
        super().__init__()
        self.encoder = CUNetPPReducedEncoder(input_channels)
        encoder_output_channels = self.encoder.sepconv2.pointwise.out_channels
        self.reconstruction_head = ReconstructionHead(
            in_channels=encoder_output_channels, out_channels=input_channels
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.reconstruction_head(x)
        return x


class CUNetPPReducedJigsaw(nn.Module):
    def __init__(
        self,
        input_channels: int,
        tile_size: int,
        num_spatial_patches: int,
        num_spectral_patches: int,
    ):
        super().__init__()
        self.encoder = CUNetPPReducedEncoder(input_channels)
        self.jigsaw_head = JigsawHead(
            encoder=self.encoder,
            num_spatial_patches=num_spatial_patches,
            num_spectral_patches=num_spectral_patches,
            input_shape=(input_channels, tile_size, tile_size),
        )

    def forward(self, x):
        x_encoded = self.encoder(x)
        x_encoded_flattened = x_encoded.view(x_encoded.size(0), -1)
        spatial_out, spectral_out = self.jigsaw_head(x_encoded_flattened)
        return spatial_out, spectral_out


class CUNetPPReducedMixed(nn.Module):
    def __init__(
        self,
        input_channels: int,
        tile_size: int,
        num_spatial_patches: int,
        num_spectral_patches: int,
    ):
        super().__init__()
        self.encoder = CUNetPPReducedEncoder(input_channels)
        encoder_output_channels = self.encoder.sepconv2.pointwise.out_channels
        self.reconstruction_head = ReconstructionHead(
            in_channels=encoder_output_channels, out_channels=input_channels
        )
        self.jigsaw_head = JigsawHead(
            encoder=self.encoder,
            num_spatial_patches=num_spatial_patches,
            num_spectral_patches=num_spectral_patches,
            input_shape=(input_channels, tile_size, tile_size),
        )

    def forward(self, x):
        x_encoded = self.encoder(x)
        x_reconstructed = self.reconstruction_head(x_encoded)
        x_encoded_flattened = x_encoded.view(x_encoded.size(0), -1)
        spatial_out, spectral_out = self.jigsaw_head(x_encoded_flattened)
        return spatial_out, spectral_out, x_reconstructed


if __name__ == "__main__":
    import torch
    from torchsummary import summary
    from thop import profile

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Initialize the model
    input_channels = 270
    num_classes = 16
    # and print the model summary
    model = CUNetPP2DReducedPixelClassification(
        input_channels=input_channels, num_classes=num_classes
    ).to(device)
    summary(model, input_size=(input_channels, 16, 16))
    # Compute FLOPS using thop
    try:
        dummy_input = torch.randn(1, input_channels, 16, 16).to(device)
        flops, params = profile(model, inputs=(dummy_input,))
        print(f"FLOPS: {flops:,}")
        print(f"Parameters: {params:,}")
    except ImportError:
        print("Install 'thop' to compute FLOPS: pip install thop")
