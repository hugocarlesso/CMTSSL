"""Implementation adapted from Justo, J. A., et al. "Sea-land-cloud segmentation in satellite hyperspectral imagery by deep learning." arXiv preprint arXiv:2310.16210 (2023).

https://github.com/NTNU-SmallSat-Lab/s_l_c_segm_hyp_img/
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class JustoLiuNet1D(nn.Module):
    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        kernel_size: int = 6,
        starting_kernels: int = 6,
    ):
        super().__init__()

        self.conv1 = nn.Conv1d(1, starting_kernels, kernel_size=kernel_size)
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(
            starting_kernels, starting_kernels * 2, kernel_size=kernel_size
        )
        self.pool2 = nn.MaxPool1d(2)

        self.conv3 = nn.Conv1d(
            starting_kernels * 2, starting_kernels * 3, kernel_size=kernel_size
        )
        self.pool3 = nn.MaxPool1d(2)

        self.conv4 = nn.Conv1d(
            starting_kernels * 3, starting_kernels * 4, kernel_size=kernel_size
        )
        self.pool4 = nn.MaxPool1d(2)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_channels)
            out = self._forward_features(dummy)
            flatten_dim = out.shape[1]

        self.fc = nn.Linear(flatten_dim, num_classes)

    def _forward_features(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)

        x = F.relu(self.conv2(x))
        x = self.pool2(x)

        x = F.relu(self.conv3(x))
        x = self.pool3(x)

        x = F.relu(self.conv4(x))
        x = self.pool4(x)

        x = torch.flatten(x, start_dim=1)
        return x

    def forward(self, x):
        if x.ndim == 4 and x.shape[2] == 1 and x.shape[3] == 1:
            x = x.squeeze(-1).squeeze(-1)  # [B, C]

        x = x.unsqueeze(1)  # [B, 1, C]
        x = self._forward_features(x)
        x = self.fc(x)
        return x


if __name__ == "__main__":
    import torch
    from torchsummary import summary
    from thop import profile

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Initialize the model
    in_channels = 270
    num_classes = 16
    # and print the model summary
    model = JustoLiuNet1D(input_channels=in_channels, num_classes=num_classes).to(
        device
    )
    summary(model, input_size=(in_channels,))
    # Compute FLOPS using thop
    try:
        dummy_input = torch.randn(1, in_channels).to(device)
        flops, params = profile(model, inputs=(dummy_input,))
        print(f"FLOPS: {flops:,}")
        print(f"Parameters: {params:,}")
    except ImportError:
        print("Install 'thop' to compute FLOPS: pip install thop")
