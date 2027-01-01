"""ConvTransE-style pair representation for relation prediction."""
from torch import nn
from torch.nn import functional as F


class PairDecoder(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2, channels: int = 50):
        super().__init__()
        self.features = nn.Sequential(
            nn.BatchNorm1d(2), nn.Dropout(dropout),
            nn.Conv1d(2, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels), nn.ReLU(), nn.Dropout(dropout),
            nn.Flatten(), nn.Linear(dim * channels, dim), nn.Dropout(dropout),
        )
        self.norm = nn.BatchNorm1d(dim)

    def forward(self, entities, pairs, target_relations):
        # Channel 0 is s, channel 1 is o. No absolute timestamp or history vocabulary.
        features = self.features(entities[pairs])
        if self.training and len(pairs) == 1:
            # Keep the last singleton batch without estimating variance from one row.
            features = F.batch_norm(features, self.norm.running_mean, self.norm.running_var,
                                    self.norm.weight, self.norm.bias, training=False)
        else:
            features = self.norm(features)
        return F.relu(features) @ target_relations.T
