"""Implementation adapted from Justo, J. A., et al. "Sea-land-cloud segmentation in satellite hyperspectral imagery by deep learning." arXiv preprint arXiv:2310.16210 (2023).

https://github.com/NTNU-SmallSat-Lab/s_l_c_segm_hyp_img/
"""

import torch
import torch.nn as nn
from typing import Tuple


def conv_block(
    in_channels: int,
    out_channels: int,
    kernel_size: Tuple[int, int] = (3, 3),
    padding: str = "same",
) -> nn.Sequential:
    """
    Creates a convolutional block consisting of Conv2D, BatchNorm, and ReLU activation.


    Remarks:
    epsilon and momentum are hyperparameters of the BatchNorm2d function. They
    control the numerical stability of the BatchNorm2d function. In this function they
    are initialized to 1e-3 and 1 - 0.99, respectively, so as to match the parameters of
    the tensorflow implementation of the "BatchNormalization" function used with
    model_2D_Justo_UNet_Simple.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size (tuple[int, int], optional): Size of the convolutional kernel.
                                                 Defaults to (3, 3).
        padding (int, optional): Padding size for the convolution. Defaults to 1.

    Returns:
        nn.Sequential: A sequential container with Conv2D, BatchNorm, and ReLU.
    """
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
        ),
        nn.BatchNorm2d(out_channels, eps=1e-3, momentum=1 - 0.99),
        nn.ReLU(),
    )


def upsampling_block(
    in_channels: int,
    out_channels: int,
    kernel_size: Tuple[int, int] = (3, 3),
    scale_factor: int = 2,
    padding: str = "same",
) -> nn.Sequential:
    """
    Creates an upsampling block consisting of Upsample, Conv2D, BatchNorm, and ReLU
    activation.


    Remarks: epsilon and momentum are hyperparameters of the BatchNorm2d function. They
    control the numerical stability of the BatchNorm2d function. In this function they
    are initialized to 1e-3 and 1 - 0.99, respectively, so as to match the parameters of
    the tensorflow implementation of the "BatchNormalization" function used with
    model_2D_Justo_UNet_Simple.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size (tuple[int, int], optional): Size of the convolutional kernel.
                                                 Defaults to (3, 3).
        scale_factor (int, optional): Scaling factor for the upsampling. Defaults to 2.
        padding (int, optional): Padding size for the convolution. Defaults to 1.

    Returns:
        nn.Sequential: A sequential container with Upsample, Conv2D, BatchNorm, and ReLU.
    """
    return nn.Sequential(
        nn.Upsample(scale_factor=scale_factor, mode="bilinear", align_corners=True),
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
        ),
        nn.BatchNorm2d(out_channels, eps=1e-3, momentum=1 - 0.99),
        nn.ReLU(),
    )


class JustoEncoder(nn.Module):
    def __init__(self, input_channels: int):
        super().__init__()
        self.conv1 = conv_block(input_channels, out_channels=6, kernel_size=(3, 3))
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 2), stride=2)

        self.conv2 = conv_block(6, 12)
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 2), stride=2)

    def forward(self, x: torch.Tensor):
        return nn.Sequential(self.conv1, self.pool1, self.conv2, self.pool2)(x)


class JustoDecoder(nn.Module):
    def __init__(self, out_channels: int):
        super().__init__()
        self.up1 = upsampling_block(12, 6)
        self.up2 = upsampling_block(in_channels=6, out_channels=out_channels)

    def forward(self, x: torch.Tensor):
        return nn.Sequential(self.up1, self.up2)(x)


class Justo2DUNetSimple(nn.Module):

    def __init__(self, input_channels: int, num_classes: int):
        super().__init__()

        self.encoder = JustoEncoder(input_channels)
        self.decoder = JustoDecoder(num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x_encoded = self.encoder(x)
        x_decoded = self.decoder(x_encoded)

        return x_decoded


class Justo2DUNetPixelClassification(nn.Module):
    def __init__(self, input_channels: int, num_classes: int):
        super(Justo2DUNetPixelClassification, self).__init__()

        self.encoder = JustoEncoder(input_channels)
        self.decoder = nn.Sequential(
            conv_block(12, 24),
            nn.AdaptiveAvgPool2d(1),  # Reduces to (batch_size, 24, 1, 1)
            nn.Flatten(start_dim=1),  # Shape: (batch_size, 24)
            nn.Linear(24, num_classes),  # Output logits for classification
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoding
        x_encoded = self.encoder(x)
        x_out = self.decoder(x_encoded)

        return x_out


class ReconstructionHeadJusto(nn.Module):
    """Reconstruction head to upsample the encoder output back to the original input size."""

    def __init__(self, in_channels, out_channels):
        """ """
        super(ReconstructionHeadJusto, self).__init__()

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


class JigsawHeadsJusto(nn.Module):
    """Jigsaw head for predicting spatial and spectral patch permutations."""

    def __init__(self, num_spatial_patches, num_spectral_patches):
        """
        Args:
            feature_dim (int): Dimension of the input feature vector.
            num_spatial_patches (int): Number of spatial patches (squared for total classes).
            num_spectral_patches (int): Number of spectral patches (squared for total classes).
        """
        super(JigsawHeadsJusto, self).__init__()
        self.hidden_dim = 192
        self.last_hidden_dim = 64
        self.num_spatial_patches = num_spatial_patches
        self.num_spectral_patches = num_spectral_patches
        self.shared_layer = nn.Sequential(
            nn.Linear(self.hidden_dim, self.last_hidden_dim), nn.ReLU()
        )

        self.classifier_1 = nn.Linear(
            self.last_hidden_dim, num_spatial_patches**2
        )  # Spatial jigsaw
        self.classifier_2 = nn.Linear(
            self.last_hidden_dim, num_spectral_patches**2
        )  # Spectral jigsaw

    def forward(self, x):
        x = self.shared_layer(x)
        spatial_out = self.classifier_1(x).view(
            -1, self.num_spatial_patches, self.num_spatial_patches
        )
        spectral_out = self.classifier_2(x).view(
            -1, self.num_spectral_patches, self.num_spectral_patches
        )
        return spatial_out, spectral_out


class JustoReconstruction(nn.Module):
    def __init__(self, input_channels: int):
        super().__init__()
        self.encoder = JustoEncoder(input_channels)
        encoder_output_channels = list(self.encoder.conv2.children())[0].out_channels
        self.reconstruction_head = ReconstructionHeadJusto(
            in_channels=encoder_output_channels, out_channels=input_channels
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.reconstruction_head(x)  # Pass through new reconstruction head
        return x


class JustoJigsaw(nn.Module):
    def __init__(
        self, input_channels: int, num_spatial_patches: int, num_spectral_patches: int
    ):
        super().__init__()
        self.encoder = JustoEncoder(input_channels)
        self.jigsaw_head = JigsawHeadsJusto(
            num_spatial_patches=num_spatial_patches,
            num_spectral_patches=num_spectral_patches,
        )

    def forward(self, x):
        x_encoded = self.encoder(x)
        x_encoded_flattened = x_encoded.view(
            x_encoded.size(0), -1
        )  # Flatten [batch_size, feature_dim]
        spatial_out, spectral_out = self.jigsaw_head(x_encoded_flattened)
        return spatial_out, spectral_out


class JustoMixed(nn.Module):
    def __init__(
        self, input_channels: int, num_spatial_patches: int, num_spectral_patches: int
    ):
        super().__init__()
        self.encoder = JustoEncoder(input_channels)
        encoder_output_channels = list(self.encoder.conv2.children())[0].out_channels
        self.reconstruction_head = ReconstructionHeadJusto(
            in_channels=encoder_output_channels, out_channels=input_channels
        )
        self.jigsaw_head = JigsawHeadsJusto(
            num_spatial_patches=num_spatial_patches,
            num_spectral_patches=num_spectral_patches,
        )

    def forward(self, x):
        x_encoded = self.encoder(x)
        x_reconstructed = self.reconstruction_head(x_encoded)
        x_encoded_flattened = x_encoded.view(
            x_encoded.size(0), -1
        )  # Flatten [batch_size, feature_dim]
        spatial_out, spectral_out = self.jigsaw_head(x_encoded_flattened)
        return spatial_out, spectral_out, x_reconstructed


# Model initialization example
if __name__ == "__main__":
    import torch
    from torchsummary import summary
    from thop import profile

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Initialize the model
    in_channels = 112
    num_classes = 3
    # and print the model summary
    model = Justo2DUNetPixelClassification(
        input_channels=in_channels, num_classes=num_classes
    ).to(device)
    # model = Justo2DUNetPixelClassification(input_channels=112).to(device)
    summary(model, input_size=(in_channels, 16, 16))
    # Compute FLOPS using thop
    try:
        dummy_input = torch.randn(1, in_channels, 16, 16).to(device)
        flops, params = profile(model, inputs=(dummy_input,))
        print(f"FLOPS: {flops:,}")
        print(f"Parameters: {params:,}")
    except ImportError:
        print("Install 'thop' to compute FLOPS: pip install thop")
