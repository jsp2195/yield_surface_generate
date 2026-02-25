#!/usr/bin/env python
# coding: utf-8

import os
import math
import random
import numpy as np
from einops import rearrange
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# -------------------------------
# Device / GPU setup (PyTorch)
# -------------------------------
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
else:
    print("⚠ No GPU found, running on CPU.")
print("🖥️ Running on:", "GPU" if torch.cuda.is_available() else "CPU")

# -------------------------------
# Data loading
# -------------------------------
image_data = np.load("encoded_mesyield_30x500_percentage_1.02cos.npy")
labels = np.load("encoded_mesyield_30x500_percentage_1.02cos.npy")

if len(labels.shape) == 3:
    labels = labels[:, :, :, np.newaxis]
if len(image_data.shape) == 3:
    image_data = image_data[:, :, :, np.newaxis]

print("Labels shape:", labels.shape)
print("Image data shape:", image_data.shape)

MAX = max(np.max(image_data), np.max(labels)) / 2
print("MAX", MAX)


def preprocess_np(x, y):
    x = x.astype(np.float32) / MAX - 1.0
    y = y.astype(np.float32) / MAX - 1.0
    return x, y


def postprocess_torch(images):
    return (images + 1.0) * MAX


BATCH_SIZE = 128
X_train, X_test, y_train, y_test = train_test_split(
    image_data, labels, test_size=0.2, random_state=42
)


class MixedDataset(Dataset):
    """Mixes sparse→dense and identity dense→dense like tf.sample_from_datasets."""

    def __init__(self, sparse_in, dense_in, identity_frac=0.05):
        self.sparse_in = sparse_in
        self.dense_in = dense_in
        self.identity_frac = identity_frac
        self.n = len(dense_in)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        j = np.random.randint(0, self.n)
        if np.random.rand() < self.identity_frac:
            x, y = self.dense_in[j], self.dense_in[j]   # dense→dense
        else:
            x, y = self.sparse_in[j], self.dense_in[j]  # sparse→dense
        x, y = preprocess_np(x, y)
        x = torch.from_numpy(x).permute(2, 0, 1)
        y = torch.from_numpy(y).permute(2, 0, 1)
        return x, y


class PairDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        x, y = preprocess_np(self.x[idx], self.y[idx])
        x = torch.from_numpy(x).permute(2, 0, 1)
        y = torch.from_numpy(y).permute(2, 0, 1)
        return x, y


IDENTITY_FRAC = 0.05
INTERP_FRAC = 0.20

train_dataset = MixedDataset(y_train, X_train, identity_frac=IDENTITY_FRAC)
test_dataset = PairDataset(y_test, X_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

steps_per_epoch = math.ceil(len(X_train) * 2 / BATCH_SIZE)
print(f"Train dataset size: {len(X_train)}, Test dataset size: {len(X_test)}")

# -------------------------------
# Diffusion schedule
# -------------------------------
timesteps = 1000
endbeta = 0.025
beta = np.linspace(0.0001, endbeta, timesteps, dtype=np.float32)
alpha = 1 - beta
alpha_bar = np.cumprod(alpha)
sqrt_alpha_bar = torch.tensor(np.sqrt(alpha_bar), dtype=torch.float32, device=device)
one_minus_sqrt_alpha_bar = torch.tensor(np.sqrt(1 - alpha_bar), dtype=torch.float32, device=device)


def generate_timestamp(num):
    return torch.randint(0, timesteps, (num,), device=device, dtype=torch.long)


def forward_noise(x_0, t):
    noise = torch.randn_like(x_0)
    a = sqrt_alpha_bar[t].view(-1, 1, 1, 1)
    b = one_minus_sqrt_alpha_bar[t].view(-1, 1, 1, 1)
    noisy = a * x_0 + b * noise
    return noisy, noise


# -------------------------------
# Model building blocks
# -------------------------------
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim, max_positions=10000):
        super().__init__()
        self.dim = dim
        self.max_positions = max_positions

    def forward(self, x):
        x = x.float()
        half_dim = self.dim // 2
        emb = math.log(self.max_positions) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class Identity(nn.Module):
    def forward(self, x, *args, **kwargs):
        return x


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x


def Upsample(dim):
    return nn.ConvTranspose2d(dim, dim, kernel_size=4, stride=2, padding=1)


def Downsample(dim):
    return nn.Conv2d(dim, dim, kernel_size=4, stride=2, padding=1)


class LayerNorm2d(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.b = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x):
        var = torch.var(x, dim=1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.g + self.b


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = LayerNorm2d(dim)
        self.fn = fn

    def forward(self, x):
        return self.fn(self.norm(x))


class Block(nn.Module):
    def __init__(self, dim, groups=8):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(groups, dim, eps=1e-5)
        self.act = nn.SiLU()

    def forward(self, x, gamma_beta=None):
        x = self.proj(x)
        x = self.norm(x)
        if gamma_beta is not None:
            gamma, beta = gamma_beta
            x = x * (gamma[:, :, None, None] + 1.0) + beta[:, :, None, None]
        return self.act(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, time_emb_dim=None, groups=8):
        super().__init__()
        self.mlp = None
        if time_emb_dim is not None:
            self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, dim_out * 2))
        self.block1 = Block(dim_out, groups=groups)
        self.block2 = Block(dim_out, groups=groups)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()
        self.in_proj = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):
        gamma_beta = None
        h = self.in_proj(x)
        if self.mlp is not None and time_emb is not None:
            gamma_beta = self.mlp(time_emb).chunk(2, dim=-1)
        h = self.block1(h, gamma_beta=gamma_beta)
        h = self.block2(h)
        return h + self.res_conv(x)


class LinearAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden = heads * dim_head
        self.to_qkv = nn.Conv2d(dim, hidden * 3, 1, bias=False)
        self.to_out = nn.Sequential(nn.Conv2d(hidden, dim, 1), LayerNorm2d(dim))

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        q = rearrange(q, 'b (h d) x y -> b h d (x y)', h=self.heads)
        k = rearrange(k, 'b (h d) x y -> b h d (x y)', h=self.heads)
        v = rearrange(v, 'b (h d) x y -> b h d (x y)', h=self.heads)

        q = q.softmax(dim=-2) * self.scale
        k = k.softmax(dim=-1)
        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)
        out = torch.einsum('b h d e, b h d n -> b h e n', context, q)
        out = rearrange(out, 'b h d (x y) -> b (h d) x y', x=h, y=w)
        return self.to_out(out)


class CrossAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden = heads * dim_head
        self.to_q = nn.Conv2d(dim, hidden, 1, bias=False)
        self.to_kv = nn.Conv2d(dim, hidden * 2, 1, bias=False)
        self.to_out = nn.Conv2d(hidden, dim, 1)

    def forward(self, x, condition):
        b, c, h, w = x.shape
        q = self.to_q(x)
        k, v = self.to_kv(condition).chunk(2, dim=1)
        q = rearrange(q, 'b (h d) x y -> b h d (x y)', h=self.heads) * self.scale
        k = rearrange(k, 'b (h d) x y -> b h d (x y)', h=self.heads)
        v = rearrange(v, 'b (h d) x y -> b h d (x y)', h=self.heads)

        sim = torch.einsum('b h d i, b h d j -> b h i j', q, k).softmax(dim=-1)
        out = torch.einsum('b h i j, b h d j -> b h i d', sim, v)
        out = rearrange(out, 'b h (x y) d -> b (h d) x y', x=h, y=w)
        return self.to_out(out)


class UnetConditional(nn.Module):
    def __init__(self, dim=64, init_dim=None, dim_mults=(1, 2, 4, 8), channels=1, resnet_block_groups=8, in_res=32):
        super().__init__()
        self.channels = channels
        self.in_res = in_res

        self.control_net = nn.Sequential(
            ResnetBlock(1, 64), Downsample(64),
            ResnetBlock(64, 128), Downsample(128),
            ResnetBlock(128, 256), Downsample(256),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU()
        )

        init_dim = init_dim if init_dim is not None else dim // 2
        self.init_conv = nn.Conv2d(2, init_dim, 7, padding=3)

        dims = [init_dim, *[dim * m for m in dim_mults]]
        in_out = list(zip(dims[:-1], dims[1:]))
        block_klass = partial(ResnetBlock, groups=resnet_block_groups)

        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        self.downs = nn.ModuleList([])
        self.cond_downsamples = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind == (len(in_out) - 1)
            self.downs.append(nn.ModuleList([
                block_klass(dim_in, dim_out, time_emb_dim=time_dim),
                block_klass(dim_out, dim_out, time_emb_dim=time_dim),
                nn.Conv2d(dim_out + dim_out, dim_out, 1),
                nn.GroupNorm(8, dim_out),
                Residual(PreNorm(dim_out, LinearAttention(dim_out))),
                Downsample(dim_out) if not is_last else Identity()
            ]))
            self.cond_downsamples.append(Downsample(256))

        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)
        self.cross_attn = CrossAttention(mid_dim)
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)

        self.ups = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind == (len(in_out) - 1)
            self.ups.append(nn.ModuleList([
                block_klass(dim_out * 2, dim_in, time_emb_dim=time_dim),
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                nn.Conv2d(dim_in + dim_in, dim_in, 1),
                nn.GroupNorm(8, dim_in),
                Residual(PreNorm(dim_in, LinearAttention(dim_in))),
                Upsample(dim_in) if not is_last else Identity()
            ]))

        self.final_conv = nn.Sequential(
            block_klass(dim * 2, dim),
            nn.Conv2d(dim, channels, 1)
        )

    def forward(self, noisy_input, time, conditional_image):
        cond = self.control_net(conditional_image)
        cond_levels = [cond]
        for d in self.cond_downsamples:
            cond_levels.append(d(cond_levels[-1]))

        cond_resized = F.interpolate(cond_levels[-1], size=noisy_input.shape[-2:], mode='bilinear', align_corners=False)
        x = self.init_conv(torch.cat([noisy_input, cond_resized], dim=1))
        t = self.time_mlp(time.float())

        skips = []
        for level, (b1, b2, blend, norm, attn, down) in enumerate(self.downs):
            x = b1(x, t)
            x = b2(x, t)
            c = F.interpolate(cond_levels[-(level + 1)], size=x.shape[-2:], mode='bilinear', align_corners=False)
            x = blend(torch.cat([x, c], dim=1))
            x = attn(norm(x))
            skips.append(x)
            x = down(x)

        x = self.mid_block1(x, t)
        c0 = F.interpolate(cond_levels[0], size=x.shape[-2:], mode='bilinear', align_corners=False)
        x = self.cross_attn(x, c0)
        x = self.mid_block2(x, t)

        for level, (b1, b2, blend, norm, attn, up) in enumerate(self.ups):
            x = torch.cat([x, skips.pop()], dim=1)
            x = b1(x, t)
            x = b2(x, t)
            c = F.interpolate(cond_levels[min(level + 1, len(cond_levels)-1)], size=x.shape[-2:], mode='bilinear', align_corners=False)
            x = blend(torch.cat([x, c], dim=1))
            x = attn(norm(x))
            x = up(x)

        return self.final_conv(x)


# -------------------------------
# Training setup
# -------------------------------
feature_size = 32
init_dim = 64
multend = 8

unet = UnetConditional(dim=64, dim_mults=(1, 2, 4, 8), channels=1, resnet_block_groups=8, in_res=feature_size).to(device)

checkpoint_directory = f"./checkpoints_4x1000MES003_{endbeta}beta_{BATCH_SIZE}batch_{init_dim}dim_{multend}mult/"
os.makedirs(checkpoint_directory, exist_ok=True)

optimizer = torch.optim.AdamW(unet.parameters(), lr=3e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5000, T_mult=2, eta_min=1e-7)


def loss_fn(real, pred):
    return F.mse_loss(pred.float(), real.float())


def train_step(cond_input, dense_target):
    unet.train()
    t = generate_timestamp(cond_input.shape[0])
    noised_dense, noise = forward_noise(dense_target, t)

    pred = unet(noised_dense, t, cond_input)
    loss = loss_fn(noise, pred)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def validation_step(cond_input, dense_target):
    unet.eval()
    t = generate_timestamp(cond_input.shape[0])
    noised_dense, noise = forward_noise(dense_target, t)
    pred = unet(noised_dense, t, cond_input)
    return loss_fn(noise, pred).item()


epochs = 500
patience = 30
best_val_loss = float('inf')
no_improvement = 0
reduce_counter = 0
REDUCE_LR_PATIENCE = 10
REDUCE_LR_FACTOR = 0.7
MIN_LR = 1e-7

for e in range(1, epochs + 1):
    print(f"\nEpoch {e}/{epochs}")
    train_losses = []

    for sparse_enc, dense_enc in train_loader:
        sparse_enc = sparse_enc.to(device)
        dense_enc = dense_enc.to(device)

        r = random.random()
        if r < IDENTITY_FRAC:
            cond = dense_enc
        elif r < IDENTITY_FRAC + INTERP_FRAC:
            alpha = torch.rand((sparse_enc.shape[0], 1, 1, 1), device=device)
            cond = alpha * sparse_enc + (1 - alpha) * dense_enc
        else:
            cond = sparse_enc

        train_losses.append(train_step(cond, dense_enc))

    avg_train = float(np.mean(train_losses))
    print(f" ➜ train loss: {avg_train:.4f}")

    val_losses = []
    for vs, vd in test_loader:
        vs, vd = vs.to(device), vd.to(device)
        val_losses.append(validation_step(vs, vd))
    avg_val = float(np.mean(val_losses))
    print(f" ➜ val   loss: {avg_val:.4f}")

    if avg_val < best_val_loss:
        best_val_loss = avg_val
        no_improvement = 0
        reduce_counter = 0
        torch.save({"model": unet.state_dict(), "epoch": e}, os.path.join(checkpoint_directory, f"ckpt-{e}.pt"))
        print(" ✓ checkpoint saved")
    else:
        no_improvement += 1
        reduce_counter += 1
        print(f" ✗ no improvement for {no_improvement} epochs")

        if reduce_counter >= REDUCE_LR_PATIENCE:
            for g in optimizer.param_groups:
                old_lr = g["lr"]
                g["lr"] = max(old_lr * REDUCE_LR_FACTOR, MIN_LR)
                print(f"🔽 Reduced LR: {old_lr:.1e} → {g['lr']:.1e}")
            reduce_counter = 0

        if no_improvement >= patience:
            print("⏹️ Early stopping")
            break

    scheduler.step()

model_save_path = (
    f'./saved_models_cos_3xMES_{endbeta}beta_'
    f'{BATCH_SIZE}batch_es_{init_dim}dim_{multend}mult_4/conditional_diffusion_unet.pt'
)
os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
torch.save(unet.state_dict(), model_save_path)
print("Model weights saved successfully.")

# Reload check
unet2 = UnetConditional(dim=64, dim_mults=(1, 2, 4, 8), channels=1, resnet_block_groups=8, in_res=feature_size).to(device)
unet2.load_state_dict(torch.load(model_save_path, map_location=device))
unet2.eval()
print("✅ Weights loaded successfully!")
