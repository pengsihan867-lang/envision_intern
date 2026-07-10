import torch
import torch.nn as nn


class IceModelCnn(nn.Module):
    """
    ice model cnn
    """

    def __init__(self, in_chans):
        super().__init__()
        layers = 5
        out_channels = [32, 64, 64, 128, 128]
        in_channels = [in_chans, *out_channels[:-1]]
        self.conv1 = nn.ModuleList([
            nn.Sequential(nn.Conv1d(in_channels=in_channels[l],
                                    out_channels=out_channels[l],
                                    kernel_size=3,
                                    stride=1,
                                    padding=1,
                                    ),
                          # nn.BatchNorm1d(num_features=out_channels[l]),
                          nn.ReLU(),
                          nn.MaxPool1d(kernel_size=2)
                          )
            for l in range(layers)
        ])

        self.conv2 = nn.ModuleList([
            nn.Sequential(nn.Conv1d(in_channels=in_channels[l],
                                    out_channels=out_channels[l],
                                    kernel_size=3,
                                    stride=1,
                                    padding=1,
                                    ),
                          # nn.BatchNorm1d(num_features=out_channels[l]),
                          nn.ReLU(),
                          nn.MaxPool1d(kernel_size=2)
                          )
            for l in range(layers)
        ])

        self.fc = nn.Linear(in_features=768, out_features=256)
        self.fc2 = nn.Linear(in_features=256, out_features=1)
        self.drop_out = nn.Dropout(0.1)

        self.act_func = nn.functional.sigmoid

    def forward(self, x1, x2):
        x1 = x1.permute(0, 2, 1)
        for c1 in self.conv1:
            x1 = c1(x1)

        x2 = x2.permute(0, 2, 1)
        for c2 in self.conv2:
            x2 = c2(x2)
        x = torch.cat((x1.flatten(1), x2.flatten(1)), 1)

        x = self.fc(x)
        x = self.fc2(x)
        x = self.drop_out(x)
        # B, W = x.shape
        # x = x.view(B, 2, -1)
        x = self.act_func(x)
        return x.flatten()
