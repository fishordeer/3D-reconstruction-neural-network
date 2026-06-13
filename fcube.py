

import os
import numpy as np
import mcubes
import torch
import torch.nn as nn


DEFAULT_ACTIVATION = "softplus"
DEFAULT_BETA = 100

class FourierFeatureMapping(nn.Module):
    def __init__(self, input_dim=3, num_frequencies=6, include_input=True):
        super().__init__()
        self.input_dim = input_dim
        self.num_frequencies = num_frequencies
        self.include_input = include_input

        freq_bands = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
        self.register_buffer("freq_bands", freq_bands * np.pi)

    @property
    def out_dim(self):
        base = self.input_dim if self.include_input else 0
        return base + self.input_dim * 2 * self.num_frequencies

    def forward(self, x):
        xb = x.unsqueeze(-1) * self.freq_bands
        sin_feat = torch.sin(xb)
        cos_feat = torch.cos(xb)
        feat = torch.cat([sin_feat, cos_feat], dim=-1).reshape(x.shape[0], -1)

        if self.include_input:
            feat = torch.cat([x, feat], dim=-1)
        return feat

def build_activation(name="softplus", beta=100):
    name = (name or "softplus").lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "softplus":
        return nn.Softplus(beta=beta)
    raise ValueError(f"不支持的激活函数: {name}")

class SDFMLP(nn.Module):
    def __init__(
        self,
        input_dim=3,
        hidden_dim=256,
        num_layers=8,
        use_fourier=False,
        num_frequencies=6,
        include_input=True,
        activation=DEFAULT_ACTIVATION,
        beta=DEFAULT_BETA,
    ):
        super().__init__()

        self.encoder = None
        first_dim = input_dim

        if use_fourier:
            self.encoder = FourierFeatureMapping(
                input_dim=input_dim,
                num_frequencies=num_frequencies,
                include_input=include_input,
            )
            first_dim = self.encoder.out_dim

        layers = []
        for i in range(num_layers):
            in_dim = first_dim if i == 0 else hidden_dim
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(build_activation(activation, beta))
        layers.append(nn.Linear(hidden_dim, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        if self.encoder is not None:
            x = self.encoder(x)
        return self.model(x)

def infer_arch_from_state_dict(state_dict, raw_arch=None):
    raw_arch = raw_arch or {}

    first_weight = state_dict["model.0.weight"]
    hidden_dim = first_weight.shape[0]
    first_in_dim = first_weight.shape[1]

    linear_weight_keys = [
        k for k in state_dict.keys()
        if k.startswith("model.") and k.endswith(".weight")
    ]
    num_layers = len(linear_weight_keys) - 1

    input_dim = int(raw_arch.get("input_dim", 3))
    hidden_dim = int(raw_arch.get("hidden_dim", raw_arch.get("hidden", hidden_dim)))
    num_layers = int(raw_arch.get("num_layers", raw_arch.get("layers", num_layers)))
    activation = raw_arch.get("activation", raw_arch.get("act", DEFAULT_ACTIVATION))
    beta = int(raw_arch.get("beta", DEFAULT_BETA))
    include_input = bool(raw_arch.get("include_input", True))
    use_fourier = bool(raw_arch.get("use_fourier", False))
    num_frequencies = raw_arch.get("num_frequencies", raw_arch.get("mapping_size", None))

    # 优先相信 state_dict，本身最可靠
    if "encoder.freq_bands" in state_dict:
        use_fourier = True
        num_frequencies = int(state_dict["encoder.freq_bands"].numel())
        include_input = (first_in_dim == input_dim + input_dim * 2 * num_frequencies)
    elif first_in_dim == input_dim:
        use_fourier = False
        num_frequencies = 0
    elif (first_in_dim - input_dim) % (2 * input_dim) == 0:
        use_fourier = True
        include_input = True
        num_frequencies = (first_in_dim - input_dim) // (2 * input_dim)
    elif first_in_dim % (2 * input_dim) == 0:
        use_fourier = True
        include_input = False
        num_frequencies = first_in_dim // (2 * input_dim)
    else:
        raise ValueError(f"无法从第一层输入维度 {first_in_dim} 推断 Fourier 配置")

    return {
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "use_fourier": use_fourier,
        "num_frequencies": int(num_frequencies),
        "include_input": include_input,
        "activation": activation,
        "beta": beta,
    }

def load_model(model_path, device):
    ckpt = torch.load(model_path, map_location=device)

    if not (isinstance(ckpt, dict) and "model" in ckpt):
        raise ValueError("fourier.py 当前保存的是纯 state_dict，缺少 center/scale，无法正确反归一化")

    if "center" not in ckpt or "scale" not in ckpt:
        raise ValueError("checkpoint 缺少 center/scale，fcube.py 无法还原到原始坐标")

    state_dict = ckpt["model"]
    raw_arch = ckpt.get("arch", {})
    center = np.asarray(ckpt["center"], dtype=np.float32)
    scale = float(ckpt["scale"])

    arch = infer_arch_from_state_dict(state_dict, raw_arch)

    model = SDFMLP(
        input_dim=arch["input_dim"],
        hidden_dim=arch["hidden_dim"],
        num_layers=arch["num_layers"],
        use_fourier=arch["use_fourier"],
        num_frequencies=arch["num_frequencies"],
        include_input=arch["include_input"],
        activation=arch["activation"],
        beta=arch["beta"],
    ).to(device)

    model.load_state_dict(state_dict)
    model.eval()
    return model, center, scale, arch

def create_grid(min_coord, max_coord, resolution):
    xs = np.linspace(min_coord[0], max_coord[0], resolution, dtype=np.float32)
    ys = np.linspace(min_coord[1], max_coord[1], resolution, dtype=np.float32)
    zs = np.linspace(min_coord[2], max_coord[2], resolution, dtype=np.float32)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    return grid.astype(np.float32)

def infer_sdf_grid(model, device, grid_points, batch_size=32768):
    model.eval()
    sdf_values = []

    flat_points = grid_points.reshape(-1, 3)
    with torch.no_grad():
        for i in range(0, flat_points.shape[0], batch_size):
            batch_points = torch.from_numpy(flat_points[i:i + batch_size]).to(device)
            pred = model(batch_points).squeeze(-1).cpu().numpy()
            sdf_values.append(pred)

    sdf_values = np.concatenate(sdf_values, axis=0)
    return sdf_values.reshape(grid_points.shape[:-1])

def extract_mesh(sdf_grid, level=0.0):
    vertices, triangles = mcubes.marching_cubes(sdf_grid, level)
    return vertices, triangles

def voxel_to_normalized_coords(vertices, min_coord, max_coord, resolution):
    vertices = vertices.astype(np.float32)
    min_coord = np.asarray(min_coord, dtype=np.float32)
    max_coord = np.asarray(max_coord, dtype=np.float32)
    return min_coord + vertices / (resolution - 1) * (max_coord - min_coord)

def denormalize_points(points, center, scale):
    return points * scale + center

def save_mesh(vertices, triangles, filename):
    dir_name = os.path.dirname(filename)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    with open(filename, "w") as f:
        for v in vertices:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for t in triangles:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")

    print(f"网格已保存到: {filename}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = "model_third.pth"

    model, center, scale, arch = load_model(model_path, device)
    print("模型结构:", arch)

   
    bound = 0.95
    resolution = 256
    min_coord = [-bound, -bound, -bound]
    max_coord = [bound, bound, bound]

    grid_points = create_grid(min_coord, max_coord, resolution)

    print("推理SDF体素网格，大约需要几分钟，请耐心等待...")
    sdf_grid = infer_sdf_grid(model, device, grid_points)*scale

    print("运行marching cubes提取网格...")
    vertices, triangles = extract_mesh(sdf_grid, level=0.0)

    vertices = voxel_to_normalized_coords(vertices, min_coord, max_coord, resolution)
    vertices = denormalize_points(vertices, -center, scale)

    save_mesh(vertices, triangles, "output_mesh_f_third.obj")
    print("重建完成")
    print("loaded center:", center, "loaded scale:", scale)

if __name__ == "__main__":
    main()
    