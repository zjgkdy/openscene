import torch

embedding_path = f"saved_text_embeddings/clip_scannet_labels_768.pt"
text_embedding = torch.load(embedding_path, map_location="cpu")

pass