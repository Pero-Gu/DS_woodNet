"""DS-WoodNet and spatial baselines for Wood-46."""
import timm
import torch
from torch import nn

NUM_CLASSES = 46


class SpectralBranch(nn.Module):
    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.spec_conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_gray = x.mean(dim=1, keepdim=True)
        fft_x = torch.fft.rfft2(x_gray, norm="backward")
        feat_amp = torch.log(torch.abs(fft_x) + 1e-8)
        return self.spec_conv(feat_amp)


class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim: int = 512, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=dropout
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.last_spatial = None
        self.last_attn = None

    def forward(self, x_spatial: torch.Tensor, x_spectral: torch.Tensor) -> torch.Tensor:
        query = x_spatial.unsqueeze(1)
        key = x_spectral.unsqueeze(1)
        value = x_spectral.unsqueeze(1)
        attn_output, _ = self.multihead_attn(query, key, value)
        attn_output = attn_output.squeeze(1)
        if not self.training:
            self.last_spatial = x_spatial.detach()
            self.last_attn = attn_output.detach()
        x = self.norm1(x_spatial + attn_output)
        x = self.norm2(x + self.ffn(x))
        return x


class DSWoodNet(nn.Module):
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        variant: str = "full",
        pretrained: bool = True,
        backbone_name: str = "convnextv2_tiny",
    ):
        super().__init__()
        self.variant = variant
        self.use_spatial = variant not in {"spectral_only"}
        self.use_spectral = variant not in {"spatial_only", "odia_only"}
        self.use_sscaf = variant in {"full", "full_center"}

        self.spatial_dim = 0
        if self.use_spatial:
            self.backbone = create_timm_model(backbone_name, pretrained=pretrained, num_classes=0)
            self.spatial_dim = self.backbone.num_features

        self.spectral_dim = 256 if self.use_spectral else 0
        if self.use_spectral:
            self.spectral_branch = SpectralBranch(out_dim=self.spectral_dim)

        self.fusion_dim = 512
        if self.use_spatial:
            self.spatial_proj = nn.Sequential(
                nn.Linear(self.spatial_dim, self.fusion_dim),
                nn.BatchNorm1d(self.fusion_dim),
                nn.ReLU(inplace=True),
            )
        if self.use_spectral:
            self.spectral_proj = nn.Sequential(
                nn.Linear(self.spectral_dim, self.fusion_dim),
                nn.BatchNorm1d(self.fusion_dim),
                nn.ReLU(inplace=True),
            )

        if self.use_spatial and self.use_spectral and self.use_sscaf:
            self.fusion_module = CrossAttentionFusion(embed_dim=self.fusion_dim, num_heads=4)
            embedding_in = self.fusion_dim
        elif self.use_spatial and self.use_spectral:
            embedding_in = self.fusion_dim * 2
            self.no_sscaf_fusion = nn.Sequential(
                nn.Linear(embedding_in, self.fusion_dim),
                nn.BatchNorm1d(self.fusion_dim),
                nn.ReLU(inplace=True),
            )
            embedding_in = self.fusion_dim
        else:
            embedding_in = self.fusion_dim

        self.embedding_head = nn.Linear(embedding_in, 512)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = []
        f_spa = None
        f_spec = None
        if self.use_spatial:
            f_spa = self.spatial_proj(self.backbone(x))
            features.append(f_spa)
        if self.use_spectral:
            f_spec = self.spectral_proj(self.spectral_branch(x))
            features.append(f_spec)

        if self.use_spatial and self.use_spectral and self.use_sscaf:
            fused = self.fusion_module(f_spa, f_spec)
        elif self.use_spatial and self.use_spectral:
            fused = self.no_sscaf_fusion(torch.cat(features, dim=1))
        else:
            fused = features[0]

        embedding = self.embedding_head(fused)
        logits = self.classifier(embedding)
        return logits, embedding

    def spectral_contribution_ratio(self) -> torch.Tensor | None:
        module = getattr(self, "fusion_module", None)
        if module is None or module.last_spatial is None or module.last_attn is None:
            return None
        spatial = torch.linalg.vector_norm(module.last_spatial, dim=1)
        attn = torch.linalg.vector_norm(module.last_attn, dim=1)
        return (attn / (spatial + 1e-8)).detach().cpu()


class CenterLoss(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, feat_dim: int = 512):
        super().__init__()
        self.centers = nn.Parameter(0.01 * torch.randn(num_classes, feat_dim))

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        batch_centers = self.centers.index_select(0, labels)
        loss = (x - batch_centers).pow(2).sum(dim=1).mean() / x.size(1)
        return loss.clamp(min=1e-12, max=1e4)


def create_timm_model(model_name: str, pretrained: bool, num_classes: int):
    return timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)


def build_model(model_key: str, pretrained: bool) -> nn.Module:
    if model_key == "resnet50":
        return create_timm_model("resnet50", pretrained=pretrained, num_classes=NUM_CLASSES)
    if model_key == "mobilenetv3_large":
        return create_timm_model("mobilenetv3_large_100", pretrained=pretrained, num_classes=NUM_CLASSES)
    if model_key == "efficientnetv2_s":
        return create_timm_model("efficientnetv2_s", pretrained=pretrained, num_classes=NUM_CLASSES)
    if model_key == "convnextv2_tiny":
        return create_timm_model("convnextv2_tiny", pretrained=pretrained, num_classes=NUM_CLASSES)
    if model_key in {"spatial_only", "spectral_only", "odia_only", "spatial_spectral_no_sscaf", "full", "full_center"}:
        variant = "full" if model_key == "full_center" else model_key
        if model_key == "spatial_spectral_no_sscaf":
            variant = "no_sscaf"
        return DSWoodNet(variant=variant, pretrained=pretrained)
    raise ValueError(f"Unknown model_key: {model_key}")


def model_uses_odia(model_key: str) -> bool:
    return model_key in {"odia_only", "spatial_spectral_no_sscaf", "full", "full_center"}


def model_uses_center(model_key: str) -> bool:
    return model_key == "full_center"
