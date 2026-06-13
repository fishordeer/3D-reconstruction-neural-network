import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from glob import glob
class FourierFeatureMapping(nn.Module):
    def __init__(self, input_dim=3, num_frequencies=6, include_input=True):
        super().__init__()
        self.input_dim = input_dim
        self.num_frequencies = num_frequencies
        self.include_input = include_input

        freq_bands = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
        self.register_buffer('freq_bands', freq_bands * np.pi)

    @property
    def out_dim(self):
        base = self.input_dim if self.include_input else 0
        return base + self.input_dim * 2 * self.num_frequencies

    def forward(self, x):
        # x: [B, 3]
        xb = x.unsqueeze(-1) * self.freq_bands  # [B, 3, L]
        sin_feat = torch.sin(xb)
        cos_feat = torch.cos(xb)
        feat = torch.cat([sin_feat, cos_feat], dim=-1)  # [B, 3, 2L]
        feat = feat.reshape(x.shape[0], -1)             # [B, 3*2L]

        if self.include_input:
            feat = torch.cat([x, feat], dim=-1)

        return feat

def compute_normalize_params(all_points: np.ndarray):
    center = all_points.mean(axis=0)
    shifted = all_points - center
    scale = np.linalg.norm(shifted, axis=1).max()
    scale = max(float(scale), 1e-12)
    return center.astype(np.float32), float(scale)

def normalize_points(points: np.ndarray, center: np.ndarray, scale: float):
    return (points - center) / (scale + 1e-12)

# ========== 数据集类 ==========
class ShapeSDFDataset(Dataset):
    def __init__(self, data_dir):
        pc_path = os.path.join(data_dir, 'pointcloud.npz')
        sdf_path = os.path.join(data_dir, 'sdf.npz')

        if not os.path.exists(pc_path):
            raise FileNotFoundError(f"找不到文件: {pc_path}")
        if not os.path.exists(sdf_path):
            raise FileNotFoundError(f"找不到文件: {sdf_path}")

        pc_data = np.load(pc_path)
        sdf_data = np.load(sdf_path)

        if 'points' not in sdf_data or 'sdf' not in sdf_data or 'grad' not in sdf_data:
            raise KeyError(f"{sdf_path} 中必须包含 points / sdf / grad")
        if 'points' not in pc_data or 'normals' not in pc_data:
            raise KeyError(f"{pc_path} 中必须包含 points / normals")

        sdf_points = sdf_data['points'].astype(np.float32)          # [M,3]
        sdf_values = sdf_data['sdf'].astype(np.float32).reshape(-1, 1)   # [M,1]
        sdf_grad   = sdf_data['grad'].astype(np.float32)            # [M,3]

        surf_points = pc_data['points'].astype(np.float32)          # [K,3]
        surf_normals = pc_data['normals'].astype(np.float32)        # [K,3]

        assert sdf_points.shape[0] == sdf_values.shape[0] == sdf_grad.shape[0], "sdf数据长度不一致"
        assert sdf_points.shape[1] == 3, "sdf points 形状应为 [M,3]"
        assert sdf_grad.shape[1] == 3, "sdf grad 形状应为 [M,3]"
        assert surf_points.shape[1] == 3, "surface points 形状应为 [K,3]"
        assert surf_normals.shape[1] == 3, "surface normals 形状应为 [K,3]"

        # ---- 统一归一化 ----
        all_points = np.concatenate([sdf_points, surf_points], axis=0)
        center, scale = compute_normalize_params(all_points)

        sdf_points_n = normalize_points(sdf_points, center, scale)
        surf_points_n = normalize_points(surf_points, center, scale)

        # 坐标缩放后，sdf 也要缩放；梯度可直接保持不变
        sdf_values_n = sdf_values  / (scale + 1e-12)

        # ---- 合并 query 点和 surface 点 ----
        # query点：监督真实 sdf + grad
        # surface点：监督 sdf=0 + grad=normal
        all_train_points = np.concatenate([sdf_points_n, surf_points_n], axis=0).astype(np.float32)
        all_train_sdf = np.concatenate(
            [sdf_values_n, np.zeros((surf_points_n.shape[0], 1), dtype=np.float32)],
            axis=0
        ).astype(np.float32)
        all_train_grad = np.concatenate([sdf_grad, surf_normals], axis=0).astype(np.float32)

        self.points = torch.from_numpy(all_train_points).float()
        self.sdf = torch.from_numpy(all_train_sdf).float()
        self.grad = torch.from_numpy(all_train_grad).float()

        self.center = center
        self.scale = scale

        assert self.points.shape[0] == self.sdf.shape[0] == self.grad.shape[0], "训练数据长度不一致"
        assert self.points.shape[1] == 3, "points 形状应为 [N,3]"
        assert self.grad.shape[1] == 3, "grad 形状应为 [N,3]"

    def __len__(self):
        return self.points.shape[0]

    def __getitem__(self, idx):
        return {
            'points': self.points[idx],
            'sdf': self.sdf[idx],
            'grad': self.grad[idx]
        }

class SDFMLP(nn.Module):
    def __init__(
        self,
        input_dim=3,
        hidden_dim=256,
        num_layers=8,
        use_fourier=False,
        num_frequencies=6,
        include_input=True
    ):
        super().__init__()

        self.use_fourier = use_fourier
        if use_fourier:
            self.encoder = FourierFeatureMapping(
                input_dim=input_dim,
                num_frequencies=num_frequencies,
                include_input=include_input
            )
            mlp_input_dim = self.encoder.out_dim
        else:
            self.encoder = None
            mlp_input_dim = input_dim

        layers = []
        for i in range(num_layers):
            in_dim = mlp_input_dim if i == 0 else hidden_dim
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.Softplus(beta=100))
        layers.append(nn.Linear(hidden_dim, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        if self.encoder is not None:
            x = self.encoder(x)
        return self.model(x)
def gradient(pred, inputs):
    grads = torch.autograd.grad(
        outputs=pred,
        inputs=inputs,
        grad_outputs=torch.ones_like(pred),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    return grads

# ========== 训练单个 epoch ==========
def train_one_epoch(model, dataloader, optimizer, device, lambda_grad=0.1):
    model.train()
    total_loss = 0.0
    total_loss_sdf = 0.0
    total_loss_grad = 0.0

    for batch in dataloader:
        points = batch['points'].to(device, non_blocking=True)
        sdf_gt = batch['sdf'].to(device, non_blocking=True)
        grad_gt = batch['grad'].to(device, non_blocking=True)

        points = points.detach().requires_grad_(True)

        sdf_pred = model(points)
        grad_pred = gradient(sdf_pred, points)

        loss_sdf = F.mse_loss(sdf_pred, sdf_gt)
        loss_grad = F.mse_loss(grad_pred, grad_gt)
        loss = loss_sdf + lambda_grad * loss_grad

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_loss_sdf += loss_sdf.item()
        total_loss_grad += loss_grad.item()

    num_batches = len(dataloader)
    return (
        total_loss / num_batches,
        total_loss_sdf / num_batches,
        total_loss_grad / num_batches
    )

# ========== 训练单个 shape ==========
def train_shape(shape_dir, device, batch_size=2048, lr=1e-4, epochs=1000, lambda_grad=0.1):
    shape_name = os.path.basename(shape_dir)
    print(f"\n开始训练 Shape: {shape_name}")

    dataset = ShapeSDFDataset(shape_dir)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=(device.type == 'cuda')
    )

    model = SDFMLP(
    input_dim=3,
    hidden_dim=256,
    num_layers=8,
    use_fourier=True,
    num_frequencies=6,
    include_input=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(epochs // 3, 1), gamma=0.5)

    best_loss = float('inf')
    best_ckpt = None

    for epoch in range(epochs):
        loss, loss_sdf, loss_grad = train_one_epoch(
            model, dataloader, optimizer, device, lambda_grad
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        print(
            f"Epoch [{epoch+1:04d}/{epochs}] "
            f"lr={current_lr:.2e} "
            f"total={loss:.6f} sdf={loss_sdf:.6f} grad={loss_grad:.6f}"
        )

        if loss < best_loss:
            best_loss = loss
            best_ckpt = {
                'model': model.state_dict(),
                'center': dataset.center.tolist(),
                'scale': float(dataset.scale),
                'arch': {
                    'input_dim': 3,
                    'hidden_dim': 256,
                    'num_layers': 8,
                    'activation': 'softplus',
                    'beta': 100
                },
                'best_epoch': epoch + 1,
                'best_loss': float(best_loss)
            }

    save_path = f'model_{shape_name}.pth'
    torch.save(best_ckpt, save_path)
    print(f"最佳模型参数保存到: {save_path}")
    print(f"最佳 epoch: {best_ckpt['best_epoch']}, 最佳 loss: {best_ckpt['best_loss']:.6f}")

def main():
    root_data_dir = './data'
    batch_size = 2048
    lr = 1e-4
    epochs = 100
    lambda_grad = 0.1
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    shape_folders = [f for f in glob(os.path.join(root_data_dir, '*')) if os.path.isdir(f)]
    print(f"发现 {len(shape_folders)} 个shape文件夹")

    if len(shape_folders) == 0:
        print("没有找到任何 shape 文件夹，请检查数据路径。")
        return
   
    shape_dir = shape_folders[4]
    train_shape(
        shape_dir=shape_dir,
        device=device,
        batch_size=batch_size,
        lr=lr,
        epochs=epochs,
        lambda_grad=lambda_grad
    )

 

if __name__ == '__main__':
    main()