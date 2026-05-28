"""
Trains a 2D-latent VAE and a matching AE (no KL) on Fashion-MNIST.
Exports data.js with:
  - 30x30 grid of decoded images for each model (base64 PNGs)
  - 2D latent coords + labels for 1000 test images (each model)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import base64, io, json, os
from PIL import Image
import numpy as np

DEVICE      = torch.device("cpu")
LATENT_DIM  = 2
EPOCHS      = 20
BATCH_SIZE  = 256
GRID_SIZE   = 30
GRID_RANGE  = 3.0
N_TEST_PTS  = 1000

CLASS_NAMES = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal",  "Shirt",   "Sneaker",  "Bag",   "Ankle boot",
]

# ── Model ─────────────────────────────────────────────────────────────────────

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.mu = nn.Linear(128, LATENT_DIM)
        self.lv = nn.Linear(128, LATENT_DIM)

    def forward(self, x):
        h = self.net(x.view(-1, 784))
        return self.mu(h), self.lv(h)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LATENT_DIM, 128), nn.ReLU(),
            nn.Linear(128, 256),        nn.ReLU(),
            nn.Linear(256, 784),        nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z)


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def reparameterize(self, mu, lv):
        std = (0.5 * lv).exp()
        return mu + std * torch.randn_like(std)

    def forward(self, x):
        mu, lv = self.encoder(x)
        z = self.reparameterize(mu, lv)
        return self.decoder(z), mu, lv


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, x):
        mu, _ = self.encoder(x)
        return self.decoder(mu), mu

# ── Loss ──────────────────────────────────────────────────────────────────────

def vae_loss(recon, x, mu, lv):
    bce = nn.functional.binary_cross_entropy(recon, x.view(-1, 784), reduction="sum")
    kl  = -0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp())
    return bce + kl

def ae_loss(recon, x):
    return nn.functional.binary_cross_entropy(recon, x.view(-1, 784), reduction="sum")

# ── Data ──────────────────────────────────────────────────────────────────────

def get_loaders():
    tf = transforms.ToTensor()
    train = datasets.FashionMNIST("./fmnist_data", train=True,  download=True, transform=tf)
    test  = datasets.FashionMNIST("./fmnist_data", train=False, download=True, transform=tf)
    return (DataLoader(train, batch_size=BATCH_SIZE, shuffle=True),
            DataLoader(test,  batch_size=BATCH_SIZE, shuffle=False))

# ── Training ──────────────────────────────────────────────────────────────────

def train_vae(loader):
    model = VAE().to(DEVICE)
    opt   = optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(EPOCHS):
        total = 0
        for x, _ in loader:
            x = x.to(DEVICE)
            opt.zero_grad()
            recon, mu, lv = model(x)
            loss = vae_loss(recon, x, mu, lv)
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"  VAE epoch {epoch+1:2d}/{EPOCHS}  loss={total/len(loader.dataset):.2f}")
    return model

def train_ae(loader):
    model = AE().to(DEVICE)
    opt   = optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(EPOCHS):
        total = 0
        for x, _ in loader:
            x = x.to(DEVICE)
            opt.zero_grad()
            recon, _ = model(x)
            loss = ae_loss(recon, x)
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"  AE  epoch {epoch+1:2d}/{EPOCHS}  loss={total/len(loader.dataset):.2f}")
    return model

# ── Export helpers ─────────────────────────────────────────────────────────────

def tensor_to_b64(t):
    arr = (t.detach().cpu().numpy() * 255).astype(np.uint8).reshape(28, 28)
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()

def build_grid(decoder):
    coords = np.linspace(-GRID_RANGE, GRID_RANGE, GRID_SIZE)
    grid = []
    total = GRID_SIZE * GRID_SIZE
    done  = 0
    with torch.no_grad():
        for z2 in coords:
            row = []
            for z1 in coords:
                z   = torch.tensor([[z1, z2]], dtype=torch.float32)
                img = decoder(z)[0]
                row.append(tensor_to_b64(img))
                done += 1
                if done % 100 == 0:
                    print(f"    grid {done}/{total}")
            grid.append(row)
    return grid  # [GRID_SIZE rows][GRID_SIZE cols], z2 outer (y), z1 inner (x)

def build_scatter(model, loader, n=N_TEST_PTS):
    points = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            mu, _ = model.encoder(x)
            for i in range(len(mu)):
                points.append({
                    "z":     [round(float(mu[i, 0]), 4), round(float(mu[i, 1]), 4)],
                    "label": int(y[i]),
                })
            if len(points) >= n:
                break
    return points[:n]

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("Downloading Fashion-MNIST...")
    train_loader, test_loader = get_loaders()

    print("\nTraining VAE (20 epochs)...")
    vae = train_vae(train_loader)

    print("\nTraining AE without KL (20 epochs)...")
    ae  = train_ae(train_loader)

    print("\nGenerating VAE latent grid...")
    vae_grid = build_grid(vae.decoder)

    print("Generating AE latent grid...")
    ae_grid  = build_grid(ae.decoder)

    print("Projecting test embeddings...")
    vae_scatter = build_scatter(vae, test_loader)
    ae_scatter  = build_scatter(ae,  test_loader)

    print("Writing data.js...")
    payload = {
        "gridSize":   GRID_SIZE,
        "gridRange":  GRID_RANGE,
        "classNames": CLASS_NAMES,
        "vaeGrid":    vae_grid,
        "aeGrid":     ae_grid,
        "vaeScatter": vae_scatter,
        "aeScatter":  ae_scatter,
    }
    js = "const VAE_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n"
    with open("data.js", "w") as f:
        f.write(js)

    size_mb = os.path.getsize("data.js") / 1e6
    print(f"\nDone! data.js written ({size_mb:.1f} MB)")
    print("Open index.html in a browser to view the demo.")

if __name__ == "__main__":
    main()
