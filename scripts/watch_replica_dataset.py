import torch

# 1. 加载 pth 文件
idx = 0

pc_path = f"/home/luoteng/dataset/Replica/replica_3d/office{str(idx)}.pth"
pc_data = torch.load(pc_path, map_location="cpu")

feat_path = f"/home/luoteng/dataset/Replica/replica_multiview_openseg/office{str(idx)}_0.pt"
feat_data = torch.load(feat_path, map_location="cpu")
mask_full = feat_data["mask_full"]
print(torch.sum(mask_full))

pass