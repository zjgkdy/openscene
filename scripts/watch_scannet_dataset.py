import torch


pc_path = f"/home/luoteng/dataset/scannet/scannet_3d/val/scene0011_00_vh_clean_2.pth"
pc_data = torch.load(pc_path, map_location="cpu")

feat_path1 = f"/home/luoteng/dataset/scannet/scannet_multiview_openseg/scene0011_00_0.pt"
feat_data1 = torch.load(feat_path1, map_location="cpu")

# feat_path2 = f"/home/luoteng/dataset/scannet/scannet_multiview_openseg/scene0000_00_1.pt"
# feat_data2 = torch.load(feat_path2, map_location="cpu")

# feat_path3 = f"/home/luoteng/dataset/scannet/scannet_multiview_openseg/scene0000_00_2.pt"
# feat_data3 = torch.load(feat_path3, map_location="cpu")
feat = feat_data1['mask_full']
sum = torch.sum(feat)

pass