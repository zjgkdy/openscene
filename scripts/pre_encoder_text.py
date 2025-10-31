import os
import sys
import clip
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from util.util import extract_clip_feature
from dataset.label_constants import *

if __name__ == "__main__":
    dataset_name = "scannet" # "scannet"
    seg_model = "openseg" # "openseg" or "lseg"

    if dataset_name == "scannet":
        labelset = list(SCANNET_LABELS_20)
    else:
        raise NotImplementedError

    if seg_model == 'openseg':
        model_name="ViT-L/14@336px"
        postfix = '_768' # the dimension of CLIP features is 768
    elif seg_model == 'lseg':
        model_name="ViT-B/32"
        postfix = '_512' # the dimension of CLIP features is 512
    else:
        raise NotImplementedError

    clip_file_name = 'saved_text_embeddings/clip_{}_labels{}.pt'.format(dataset_name, postfix)
    text_features = extract_clip_feature(labelset, model_name=model_name)
    torch.save(text_features, clip_file_name)