## OpenScene: 3D Scene Understanding with Open Vocabularies

### 1 Method

<img src="pictures/pipeline.png" style="zoom: 80%;" />

#### 1.1 Image Feature Fusion

+ **Image Feature Extraction**

  使用开放词汇2D语义分割的预训练模型 $\mathcal{E}^{2 \mathrm{D}}$ （OpenSeg/LSeg）提取输入RGB图像的像素特征：
  $$
  \mathbf{I}_i \in \mathbb{R}^{H \times W \times C}
  $$

+ **2D-3D Pairing**

  对于给定3D点 ${\mathbf{p}}\in\mathbb R^3$，使用内参矩阵和外参矩阵将其对齐到像素坐标系：
  $$
  \mathbf{u}_i=I_i \cdot E_i \cdot {\mathbf{p}}
  $$
  对于提供深度图像的数据集，可以使用深度图像进行遮挡测试以保证像素仅与可视点配对。

+ **Fusing Per-Pixel Features**

  通过2D-3D配对，获得3D点在 $\text{i-th}$ 图像帧中对应的2D特征：
  $$
  \mathbf{f}_i=\mathbf{I}_i(\mathbf{u}_i) \in \mathbb{R}^C
  $$
  假设共有 $K$ 个视图可以与给定3D点 $\mathbf p$ 关联，使用平均池化策略融合所有关联的2D特征，获得单个特征向量：
  $$
  \mathbf{f}^{2 \mathrm{D}}=\phi\left(\mathbf{f}_1, \cdots, \mathbf{f}_K\right),\quad \phi: \mathbb{R}^{K \times C} \mapsto \mathbb{R}^C
  $$
  对每个3D点执行融合特征提取构建出特征点云：
  $$
  \mathbf{F}^{2 \mathrm{D}}=\left\{\mathbf{f}_1^{2 \mathrm{D}}, \cdots, \mathbf{f}_M^{2 \mathrm{D}}\right\} \in \mathbb{R}^{M \times C}
  $$

#### 1.2 3D Distillation

+ **3D Feature Extraction**

  使用 3D Backbone 网络模型 $\mathcal{E}^{3 \mathrm{D}}$（MinkowskiNet18A）提取输入点云的逐点特征：
  $$
  \mathbf{F}^{3 \mathrm{D}}=\mathcal{E}^{3 \mathrm{D}}(\mathbf{P})=\left\{\mathbf{f}_1^{3 \mathrm{D}}, \cdots, \mathbf{f}_M^{3 \mathrm{D}}\right\}, \quad \mathcal{E}^{3 \mathrm{D}}: \mathbb{R}^{M \times 3} \mapsto \mathbb{R}^{M \times C}
  $$

+ **3D Distillation**

  使用 Cosine Similarity Loss 将视觉-语言知识蒸馏到3D网络模型，使得3D模型的输出与CLIP位于相同的嵌入空间：
  $$
  \mathcal{L}=1-\cos \left(\mathbf{F}^{2 \mathrm{D}}, \mathbf{F}^{3 \mathrm{D}}\right)
  $$

#### 1.3 2D-3D Feature Ensemble

*动机：2D特征适合预测小物体或模糊几何形状的物体，3D特征适合预测独特形状的物体，设计2D-3D集成方法获得混合特征以产生更好的性能。*

使用CLIP文本编码器 $\mathcal{E}^{\text{text}}$ 提取所有文本提示的嵌入特征：
$$
\mathbf{T}=\left\{\mathbf{t}_1, \cdots, \mathbf{t}_N\right\} \in \mathbb{R}^{N \times C}
$$
计算每个点的2D聚合特征 $\mathbf f^{\text{2D}}$ 和3D蒸馏特征 $\mathbf f^{\text{3D}}$ 与文本特征的余弦相似度：
$$
\mathbf{s}_n^{2 \mathrm{D}}=\cos \left(\mathbf{f}^{2 \mathrm{D}}, \mathbf{t}_n\right), \quad \mathbf{s}_n^{3 \mathrm{D}}=\cos \left(\mathbf{f}^{3 \mathrm{D}}, \mathbf{t}_n\right)
$$
使用所有文本提示中的最大相似度作为两个特征的 ensemble scores：
$$
s^{\text{2D}}=\max_n(s_n^\text{2D}),\quad s^{\text{3D}}=\max_n(s_n^\text{3D})
$$
选择具有更高 ensemble score 的特征作为2D-3D集成特征：
$$
\mathbf f^{\text{2D3D}} = \begin{cases}\mathbf  f^{\text{2D}}, & \text { if } s^{\text{2D}}>s^{\text{3D}} \\ \mathbf f^{\text{3D}}, & \text { otherwise }\end{cases}
$$

#### 1.4 Inference

对于 zero-shot 3D语义分割任务，通过最大化 2D-3D 集成特征与文本特征的相似度获得最终的语义标签：
$$
\text{label}=\operatorname{argmax}_n\left\{\cos \left(\mathbf{f}^{2 \mathrm{D} 3 \mathrm{D}}, \mathbf{t}_n\right)\right\}
$$



### 2 Experimental Results

#### 2.1 Zero-Shot 3D Semantic Segmentation

<img src="pictures/Table1.png" style="zoom:80%;" />

#### 2.2 Closed-Vocabulary 3D Semantic Segmentation Evaluation

+ **Quantitative Comparison**

  <img src="pictures/Table2.png" style="zoom:80%;" />

  本文方法与最先进的监督方法相比性能存在明显差距，但是与几年前的完全监督方法性能相当，并且由于最先进的Zero-Shot方法。

+ **Qualitative Comparison**

  <img src="pictures/Figure4.png" style="zoom:80%;" />

+ **Impact of Increasing the Number of Object Classes**

  选择出现频率最高的 $K$ 个类别进行分割性能评估：

  ![](pictures/Table3.png)

  Table (a)：随着类别数量的增加，我们的Zero-Shot方法性能逐渐超过完全监督方法。

  Table (b)：完全监督方法在尾部类别上性能严重退化，我们的Zero-Shot方法不依赖与3D标记数据因此性能更加稳健。

#### 2.3 Ablation Studies & Analysis

+ **2D-3D集成特征的有效性**

  <img src="pictures/Table4.png" style="zoom:80%;" />

+ **2D/3D特征的使用频率**

  <img src="pictures/Table5.png" style="zoom:80%;" />

  + 大多数预测选择3D特征，表明3D蒸馏模型的价值。
  + 2D特征的使用频率随着类别数量的增加而增加，表明2D特征对于长尾类别更为重要， 因为长尾类别样本数量较小。





#### 

