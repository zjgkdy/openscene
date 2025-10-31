## Openscene Source Code

<img src="./pictures/pipeline.png" style="zoom: 80%;" />

### 1 Multi-view Feature Fusion

#### 1.1 多视图特征融合

+ 根据相机内外参，将场景点云从世界坐标系对齐到多视图的像素平面，并进行像素边界检测和深度遮挡检测：

  ```python
  # 对齐到像素坐标系
  world_to_camera = np.linalg.inv(camera_to_world)
  p = np.matmul(world_to_camera, coords_new) 
  p[0] = (p[0] * intrinsic[0][0]) / p[2] + intrinsic[0][2]
  p[1] = (p[1] * intrinsic[1][1]) / p[2] + intrinsic[1][2]
  pi = np.round(p).astype(int)     
  # 是否在像素平面内检测
  inside_mask = (pi[0] >= self.cut_bound) * (pi[1] >= self.cut_bound) \
              * (pi[0] < self.image_dim[0]-self.cut_bound) \
              * (pi[1] < self.image_dim[1]-self.cut_bound)
  # 遮挡检测
  if depth is not None:
      depth_cur = depth[pi[1][inside_mask], pi[0][inside_mask]] 
      occlusion_mask = np.abs(depth[pi[1][inside_mask], pi[0][inside_mask]]
                              - p[2][inside_mask]) <= self.vis_thres * depth_cur
      inside_mask[inside_mask == True] = occlusion_mask
  else:
      front_mask = p[2]>0 
      inside_mask = front_mask*inside_mask
  # 获得点云和图像的坐标对应关系: mapping = {[x,y,mask]}
  mapping = np.zeros((3, coords.shape[0]), dtype=int)
  mapping[0][inside_mask] = pi[1][inside_mask]
  mapping[1][inside_mask] = pi[0][inside_mask]
  mapping[2][inside_mask] = 1
  ```

+ 使用预训练 OpenSeg / Lseg 模型提取场景多视图的像素特征：

  ```python
  # 读取图像的Bytes数据
  np_image_string = read_bytes(img_dir) 
  # 使用OpenSeg模型提取像素特征
  results = openseg_model.signatures['serving_default'](
          inp_image_bytes=tf.convert_to_tensor(np_image_string),
          inp_text_emb=text_emb) 
  image_embedding_feat = results['ppixel_ave_feat'][:, :crop_sz[0], :crop_sz[1]]
  # 使用近邻插值将像素特征图的尺度resize到输入图像尺度
  feat_2d = tf.cast(tf.image.resize_nearest_neighbor(
      image_embedding_feat, img_size, align_corners=True)[0], dtype=tf.float16).numpy()
  ```
  
+ 根据点在各视图中的坐标传递像素特征，并使用平均池化融合所有视图中的对应特征作为点云的真值特征：

  ```python
  # 根据坐标对应关系将2D像素特征传递给3D点，并记录每个点对应的有效视图数量
  feat_2d_3d = feat_2d[:, mapping[:, 1], mapping[:, 2]].permute(1, 0) 
  counter[mask!=0]+= 1
  # 平均池化获得点云的多视图融合真值特征
  sum_features[mask!=0] += feat_2d_3d[mask!=0]
  feat_bank = sum_features/counter
  ```

+ 将场景点云进行多次随机采样，保存采样点云块的CLIP真值特征和采样特征掩码。

  ```python
  # 点云采样：对于训练集，将每个场景点云随机采样成多个块；对于验证集，输出完整的场景点云。
  if split== 'train': 
      args.n_split_points = 20000
      args.num_rand_file_per_scene = 5
  else: 
      args.n_split_points = 2000000
      args.num_rand_file_per_scene = 1
  rand_ind = np.random.choice(range(n_points), args.n_split_points, replace=False)
  
  # 保存CLIP真值特征和采样特征掩码
  mask_entire = torch.zeros(n_points, dtype=torch.bool)
  mask_entire[rand_ind] = True # 随机采样掩码
  mask = torch.zeros(n_points, dtype=torch.bool)
  mask[point_ids] = True # CLIP真值特征的掩码
  mask_entire = mask_entire & mask # 存在CLIP真值特征的随机采样点云掩码
  torch.save({"feat": feat_bank[mask_entire].half().cpu(),  
              "mask_full": mask_entire
  },  os.path.join(out_dir, scene_id +'_%d.pt'%(n)))
  ```

#### 1.2 ScanNet 数据集结构

+ **scannet2d**

  存储 $1513$ 个不同场景的多视图信息：

  + color: 多视颜色图像。
  + depth：多视深度图像。
  + label：多视图的语义标签。
  + pose：多视图的相机姿态。

+ **scannet3d**

  存储完整的原始场景点云信息：

  + pth 文件数据结构: 
    + array[0]: 点云坐标，维度 $\text{torch.Size([N, 3])}$，$N$ 是完整场景点云的点数。
    + array[1]: 颜色特征，维度 $\text{torch.Size([N, 3])}$。
    + array[2]: 语义标签，维度 $\text{torch.Size([N])}$​。
  + 数据划分：
    + train：共 $1201$ 个样本。
    + val：共 $312$ 个样本。

+ **scannet_multiview_openseg**

  存储随机采样点云块的多视图融合特征信息：

  + pt 文件数据结构: 

    + "feat": 采样点云的多视图融合真值特征，维度 $\text{torch.Size([n, 768])}$，$n$ 是采样的CLIP真值特征数量，$768$ 为特征通道数。

    + "mask_full": 采样点云的掩码，维度 $\text{torch.Size([N])}$，==torch.sum(feat["mask_full"])=n== 。

  + 数据划分：
    + train：每个场景随机采样 $5$ 个点云块。
    + val：每个场景只包含 $1$​ 个完整点云。



### 2 DataLoader

#### 2.1 训练集数据的加载 (FusedFeatureLoader)

+ 加载完整的原始场景点云，施加局部几何扰动的数据增强：

  ```python
  # 加载完整的场景点云：坐标、RGB、语义标签
  locs_in, feats_in, labels_in = torch.load(self.data_paths[index])
  # 局部几何扰动
  locs = self.prevoxel_transforms(locs_in) if self.aug else locs_in 、
  ```

+ 对完整的场景点云进行体素化下采样：

  ```python
  # 数据增强：全局随机旋转
  for axis_ind, rot_bound in enumerate(self.rotation_augmentation_bound):
      theta = 0
      axis = np.zeros(3)
      axis[axis_ind] = 1
      theta = np.random.uniform(*rot_bound)
      rot_mats.append(M(axis, theta))
  np.random.shuffle(rot_mats)
  rot_mat = rot_mats[0] @ rot_mats[1] @ rot_mats[2]
  # 坐标尺度缩放到体素空间
  scale = 1 / self.voxel_size
  scale *= np.random.uniform(*self.scale_augmentation_bound)
  np.fill_diagonal(voxelization_matrix[:3, :3], scale)
  # 在全局点云上应用变换矩阵
  rigid_transformation = voxelization_matrix @ rot_mat
  homo_coords = np.hstack((coords, np.ones((coords.shape[0], 1), dtype=coords.dtype)))
  coords_aug = np.floor(homo_coords @ rigid_transformation.T[:, :3])
  # 对齐体素坐标到原点
  min_coords = coords_aug.min(0)
  coords_aug = np.floor(coords_aug - min_coords)
  # 量化体素坐标，建立点与体素的对应关系：inds-量化体素中首次出现点的索引，inds_reverse-每个点对应的体素索引
  discrete_coords = np.floor(coords / np.array(quantization_size)) 
  key = fnv_hash_vec(discrete_coords) # 体素坐标映射到哈希键
  _, inds, inds_reverse = np.unique(key, return_index=True, return_inverse=True)
  # 对体素后的点云数据增强：针对颜色或纹理特征以及翻转
  locs, feats, labels = self.input_transforms(locs, feats, labels)
  ```

+ 随机选择原始场景的采样体素点云块进行训练：

  ```python
  # 随机选择带CLIP真值特征的采样点云块
  nn_occur = np.random.randint(n_occur)
  processed_data = torch.load(join(self.datapath_feat, scene_name+'_%d.pt'%(nn_occur)))
  feat_3d, mask_chunk = processed_data['feat'], processed_data['mask_full'] 
  # 提取采样点云块中的量化体素点
  mask_ind = mask_chunk.nonzero(as_tuple=False)[:, 0] # 采样点云块的点索引
  index1 = - torch.ones(mask_chunk.shape[0], dtype=int)
  index1[mask_ind] = mask_ind
  index1 = index1[vox_ind] # 原始场景点云的体素点索引
  chunk_ind = index1[index1!=-1] # 采样点云块的体素点索引（带CLIP真值特征）
  # 从采样点云块中提取量化体素特征
  index2 = torch.zeros(mask_chunk.shape[0])
  index2[mask_ind] = 1
  index3 = torch.cumsum(index2, dim=0, dtype=int) # 为True点编号
  indices = index3[chunk_ind] - 1 # 采样点云块的体素点序号
  feat_3d = feat_3d[indices]
  # 采样体素点云的掩码
  mask = mask_chunk[vox_ind] 
  ```

+ 加载的训练数据结构：

  ```python
  """
  :return:    		coords:  N x 4 (batch,x,y,z)  原始场景点云的体素化坐标
                      feats:   N x 3                原始场景点云的体素化RGB特征
                      labels:  N                    原始场景点云的体素化语义标签
                      feat_3d: (N-n) x D            采样体素点云块的CLIP真值特征
                      mask:    N                    采样体素点云块的掩码
  """
  ```

#### 2.2 验证集数据的加载 (Point3DLoader)

+ 加载完整的原始场景点云：

  ```python
  # 加载完整的场景点云：坐标、RGB、语义标签
  locs_in, feats_in, labels_in = torch.load(self.data_paths[index])
  ```

+ 对完整的场景点云进行体素化下采样：

  ```python
  # 坐标尺度缩放到体素空间
  scale = 1 / self.voxel_size
  scale *= np.random.uniform(*self.scale_augmentation_bound)
  np.fill_diagonal(voxelization_matrix[:3, :3], scale)
  # 在全局点云上应用变换矩阵
  rigid_transformation = voxelization_matrix
  homo_coords = np.hstack((coords, np.ones((coords.shape[0], 1), dtype=coords.dtype)))
  coords_aug = np.floor(homo_coords @ rigid_transformation.T[:, :3])
  # 对齐体素坐标到原点
  min_coords = coords_aug.min(0)
  coords_aug = np.floor(coords_aug - min_coords)
  # 量化体素坐标，建立点与体素的对应关系：inds-量化体素中首次出现点的索引，inds_reverse-每个点对应的体素索引
  discrete_coords = np.floor(coords / np.array(quantization_size)) 
  key = fnv_hash_vec(discrete_coords) # 体素坐标映射到哈希键
  _, inds, inds_reverse = np.unique(key, return_index=True, return_inverse=True)
  ```
  
+ 加载的原始场景完整体素点云数据结构：

  ```python
  """
  :return:    		coords:  n x 4 (batch,x,y,z)  原始场景点云的体素化坐标
                      feats:   n x 3                原始场景点云的体素化RGB特征
                      labels:  N                    原始场景点云的语义标签
                      inds_reconstruct: N           原始场景点云的对应体素索引
  """
  ```
  
  

### 3 模型蒸馏训练与测试

#### 3.1 模型蒸馏

+ 使用预先提取的多视图融合CLIP特征监督点云语义分割模型的训练：

  ```python
  (coords, feat, label_3d, feat_3d, mask) = batch_data # 加载训练数据
  coords[:, 1:4] += (torch.rand(3) * 100).type_as(coords) # 增加空间间距，减少体素哈希冲突，提高并行效率和训练稳定性
  sinput = SparseTensor(feat.cuda(), coords.cuda()) # 转为稀疏张量
  output_3d = model(sinput) # 预测体素点云的3D-CLIP特征
  output_3d = output_3d[mask] # 获取采样体素点云块的预测特征
  loss = (1 - torch.nn.CosineSimilarity()(output_3d, feat_3d)).mean() # 蒸馏损失
  ```

  ==为什么每次输入到网络中的是完整场景的体素点云，而不是采样块的体素点云？==

#### 3.2 蒸馏模型测试

+ 使用预训练CLIP文本编码器将语义类文本编码成嵌入特征：

  ```python
  # "ViT-L/14@336px" # the big model that OpenSeg uses
  clip_pretrained, _ = clip.load(model_name, device='cuda', jit=False)
  text = clip.tokenize(labelset) # 将语义类别转为tokenID
  text_features = clip_pretrained.encode_text(text) # 类文本特征编码
  text_features = text_features / text_features.norm(dim=-1, keepdim=True) # 归一化
  ```

+ 测试蒸馏模型的点云语义分割性能：

  ```python
  (coords, feat, label, inds_reverse) = batch_data # 加载测试数据
  sinput = SparseTensor(feat.cuda(non_blocking=True), coords.cuda(non_blocking=True)) # 转为稀疏张量
  output = model(sinput) #  预测体素点云的3D-CLIP特征
  output = output[inds_reverse, :] # 将体素3D-CLIP特征映射会原始场景点云
  output = output.half() @ text_features.t() # 计算点的3D-CLIP特征与类文本嵌入特征的余弦相似度
  loss = criterion(output, label) # 交叉熵损失
  output = torch.max(output, 1)[1] # 最大化余弦相似度获得预测语义标签
  intersection, union, target = intersectionAndUnionGPU(output, label.detach(),
                                                        args.classes, args.ignore_label) # 计算IoU
  ```

  





### 