
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# Six crop disease categories
CLASS_NAMES = [
    "Cucumber__Healthy",
    "Cucumber__Powdery_Mildew",
    "Cucumber__Downy_Mildew",
    "Onion__Healthy",
    "Onion__Iris_Yellow_Virus",
    "Onion__Leaf_Blight"
]

NUM_CLASSES = len(CLASS_NAMES)


# Bidirectional Mamba-inspired block
class BiMambaInspiredBlock(nn.Module):

    def __init__(self, dim):
        super().__init__()

        self.inp = nn.Linear(dim, dim * 2)
        self.decay = nn.Parameter(torch.zeros(dim))
        self.out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):

        batch, n, d = x.shape

        u, g = self.inp(x).chunk(2, dim=-1)

        a = torch.sigmoid(self.decay.float())

        v = (1 - a) * torch.tanh(u.float())

        idx = torch.arange(n, device=x.device)

        dist = (
            idx.view(n, 1) -
            idx.view(1, n)
        ).float()

        log_a = F.logsigmoid(
            self.decay.float()
        ).view(d, 1, 1)

        forward = (
            torch.exp(
                dist.clamp(min=0).unsqueeze(0) * log_a
            ) * (dist >= 0)
        )

        backward = (
            torch.exp(
                (-dist).clamp(min=0).unsqueeze(0) * log_a
            ) * (dist <= 0)
        )

        y = torch.einsum(
            "dts,bsd->btd",
            forward + backward,
            v
        )

        y = y.to(x.dtype) * torch.sigmoid(g)

        return self.norm(self.out(y) + x)


# Hybrid LeViT and Bidirectional Mamba model
class HybridCropModel(nn.Module):

    def __init__(self, n_classes=6, token_dim=128):
        super().__init__()

        self.levit = timm.create_model(
            "levit_128s",
            pretrained=True,
            num_classes=0
        )

        # Freeze pretrained LeViT parameters
        for p in self.levit.parameters():
            p.requires_grad = False

        # Patch embedding
        self.patch = nn.Conv2d(
            3,
            token_dim,
            kernel_size=16,
            stride=16
        )

        self.bimamba = BiMambaInspiredBlock(token_dim)

        self.norm = nn.LayerNorm(token_dim)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(
                self.levit.num_features + token_dim,
                512
            ),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(512, n_classes)
        )

    def forward(self, x):

        self.levit.eval()

        with torch.no_grad():
            levit_features = self.levit(x).flatten(1)

        tokens = self.patch(x).flatten(2).transpose(1, 2)

        mamba_features = self.bimamba(tokens)

        mamba_features = self.norm(
            mamba_features
        ).mean(dim=1)

        combined = torch.cat(
            [levit_features, mamba_features],
            dim=1
        )

        return self.classifier(combined)


# Device selection
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if __name__ == "__main__":
    model = HybridCropModel(NUM_CLASSES).to(DEVICE)

    sample = torch.randn(2, 3, 224, 224).to(DEVICE)

    with torch.no_grad():
        output = model(sample)

    print("Model output shape:", output.shape)
    print("Expected: (2, 6)")
