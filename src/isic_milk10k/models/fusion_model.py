import torch
import torch.nn as nn
import timm


class DualImageMetadataModel(nn.Module):
    def __init__(
        self,
        backbone: str,
        num_classes: int,
        metadata_dim: int,
        pretrained: bool = True,
        metadata_hidden_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.clinical_encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )

        self.dermoscopy_encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )

        image_feature_dim = self.clinical_encoder.num_features

        self.metadata_dim = metadata_dim

        if metadata_dim > 0:
            self.metadata_encoder = nn.Sequential(
                nn.Linear(metadata_dim, metadata_hidden_dim),
                nn.BatchNorm1d(metadata_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
            metadata_out_dim = metadata_hidden_dim
        else:
            self.metadata_encoder = None
            metadata_out_dim = 0

        fusion_dim = image_feature_dim * 2 + metadata_out_dim

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, num_classes),
        )

    def forward(self, clinical_image, dermoscopy_image, metadata=None):
        clinical_features = self.clinical_encoder(clinical_image)
        dermoscopy_features = self.dermoscopy_encoder(dermoscopy_image)

        features = [clinical_features, dermoscopy_features]

        if self.metadata_encoder is not None:
            if metadata is None:
                raise ValueError("metadata tensor is required because metadata_dim > 0")
            metadata_features = self.metadata_encoder(metadata)
            features.append(metadata_features)

        fused = torch.cat(features, dim=1)
        logits = self.head(fused)

        return logits
