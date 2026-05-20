import os
import json
import torch
import numpy as np

import copy
import transformers
from torch.utils.data import Dataset

# 处理相对导入问题：当直接运行文件时使用绝对导入
try:
    from .utils import *
except ImportError:
    # 如果相对导入失败，尝试绝对导入
    import sys
    import os
    # 添加项目根目录到路径（假设项目根目录是PointLLM）
    current_file = os.path.abspath(__file__)
    # 找到pointllm包的根目录
    # 当前文件路径: .../PointLLM/pointllm/data/omni3d_point_dataset.py
    # 需要添加: .../PointLLM 到sys.path
    current_dir = os.path.dirname(current_file)  # .../PointLLM/pointllm/data
    data_dir = os.path.dirname(current_dir)      # .../PointLLM/pointllm
    project_root = os.path.dirname(data_dir)     # .../PointLLM
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from pointllm.data.utils import *


class OmniObject3DPointCloudDataset(Dataset):
    def __init__(self, 
                data_path=None, 
                anno_path=None, 
                tokenizer=None, 
                pointnum=8192, 
                split='train', 
                conversation_types=None, 
                use_color=True, 
                data_args=None):
        super(OmniObject3DPointCloudDataset, self).__init__()
        self.data_path = data_path
        self.anno_path = anno_path
        self.tokenizer = tokenizer
        self.split = split
        self.conversation_types = conversation_types
        self.pointnum = pointnum
        self.use_color = use_color
        self.data_args = data_args
        self.normalize_pc = True

        self.list_data_dict = []
        for class_dir in os.listdir(self.data_path):
            for object_dir in os.listdir(os.path.join(self.data_path, class_dir)):
                if any([object == str(object_dir) for object in ["chili_001", "chili_002", "chair_027", "chair_029", "chair_028", "anise_011"]]):
                    continue
                self.list_data_dict.append({
                    "object_id": str(object_dir),
                    "point_cloud_path": os.path.join(self.data_path, class_dir, object_dir, "Scan", "Scan.npy"),
                })
        
        
    def _load_point_cloud(self, point_cloud_path):
        point_cloud = np.load(point_cloud_path)

        if self.normalize_pc:
            point_cloud = self.pc_norm(point_cloud)

        if not self.use_color:
            point_cloud = point_cloud[:, :3]

        return point_cloud
        
    def pc_norm(self, pc):
        """ pc: NxC, return NxC """
        xyz = pc[:, :3]
        other_feature = pc[:, 3:]

        centroid = np.mean(xyz, axis=0)
        xyz = xyz - centroid
        m = np.max(np.sqrt(np.sum(xyz ** 2, axis=1)))
        xyz = xyz / m

        pc = np.concatenate((xyz, other_feature), axis=1)
        return pc

    def __getitem__(self, index):
        object_id = self.list_data_dict[index]["object_id"]
        point_cloud_path = self.list_data_dict[index]["point_cloud_path"]
        point_cloud = np.load(point_cloud_path)

        return {
            "object_ids": object_id,
            "point_clouds": torch.from_numpy(point_cloud.astype(np.float32)),
        }

    
    def __len__(self):
        return len(self.list_data_dict)

if __name__ == "__main__":
    dataset = OmniObject3DPointCloudDataset(data_path="/mnt/d/qile/code/PointLLM/data/omniobject3d_data/dataset/sampled_pc")
    print(len(dataset))
    print(dataset[0])
    print(dataset[0]["point_clouds"].shape)
