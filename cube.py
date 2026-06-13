import torch
import numpy as np
import mcubes
import os
import torch.nn as nn
import torch
import numpy as np
import mcubes
import trimesh
import os
import torch.nn as nn


class SDFMLP(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=256, num_layers=8):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.append(nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Linear(hidden_dim, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)
def load_model(model_path, device):
    ckpt = torch.load(model_path, map_location=device)

    model = SDFMLP().to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    center = np.array(ckpt['center'], dtype=np.float32)
    scale = float(ckpt['scale'])

    return model, center, scale


def create_grid(min_coord, max_coord, resolution):
    xs = np.linspace(min_coord[0], max_coord[0], resolution)
    ys = np.linspace(min_coord[1], max_coord[1], resolution)
    zs = np.linspace(min_coord[2], max_coord[2], resolution)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1)  # (res,res,res,3)
    return grid.astype(np.float32)

def infer_sdf_grid(model, device, grid_points, batch_size=32768):
    model.eval()
    sdf_values = []
    with torch.no_grad():
        points = torch.from_numpy(grid_points.reshape(-1, 3)).float().to(device)
        for i in range(0, points.shape[0], batch_size):
            batch_points = points[i:i+batch_size]
            pred = model(batch_points)
            sdf_values.append(pred.cpu().numpy())
    sdf_values = np.concatenate(sdf_values, axis=0)
    return sdf_values.reshape(grid_points.shape[:-1])

def extract_mesh(sdf_grid, level, voxel_size):
    
    vertices, triangles = mcubes.marching_cubes(sdf_grid, level)
    
    vertices = vertices * voxel_size
    return vertices, triangles

def denormalize_points(pts, center, scale):
    
    return pts * scale + center

import os
def save_mesh(vertices, triangles, filename):
    dir_name = os.path.dirname(filename)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    with open(filename, 'w') as f:
        
        for v in vertices:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")

        
        for t in triangles:
            f.write(f"f {t[0]+1} {t[1]+1} {t[2]+1}\n")

    print(f"网格已保存到: {filename}")



def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model_path = 'model_fifth.pth'
    
    center = np.array([0.0, 0.0, 0.0], dtype=np.float32)  
    scale = 1.0 
    model, center, scale = load_model(model_path, device)
    
    

    
    bound = 1.0  # 坐标范围是[-bound, bound]
    resolution = 256

   
    min_coord = [-bound, -bound, -bound]
    max_coord = [bound, bound, bound]
    grid_points = create_grid(min_coord, max_coord, resolution)

    print("推理SDF体素网格，大约需要几分钟，请耐心等待...")

    sdf_grid = infer_sdf_grid(model, device, grid_points)

    print("运行marching cubes提取网格...")

    
    voxel_size = (max_coord[0] - min_coord[0]) / (resolution - 1)

    vertices, triangles = extract_mesh(sdf_grid, level=0.0, voxel_size=voxel_size)

   
    vertices = denormalize_points(vertices + np.array(min_coord), center, scale)
   
    save_mesh(vertices, triangles, 'output_mesh_f_fifth.obj')

    print("重建完成")

if __name__ == '__main__':
    main()