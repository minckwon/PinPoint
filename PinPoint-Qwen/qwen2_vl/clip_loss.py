import torch
from torch import nn
import torch.nn.functional as F

def compute_contrastive_loss(image_features, text_features, temperature=0.1):
    image_features = F.normalize(image_features, p=2, dim=-1, eps=1e-6)
    text_features = F.normalize(text_features, p=2, dim=-1, eps=1e-6)
    
    # compute logits: [B, d] x [d, B] => [B, B]
    logits = image_features @ text_features.T
    logits = logits / temperature  # 온도 스케일링
    
    # dignoal indices will be the answer label
    batch_size = image_features.size(0)
    labels = torch.arange(batch_size, device=image_features.device)
    
    # calculate cross entropy loss
    loss_i2t = F.cross_entropy(logits, labels)      # image -> text
    loss_t2i = F.cross_entropy(logits.T, labels)      # text -> image
    loss = (loss_i2t + loss_t2i) / 2.0
    
    return loss 

def compute_intra_image_loss(image_features, text_features, temperature=0.1):
    ques_feature_norm = F.normalize(text_features.unsqueeze(0), dim=-1)      # Shape: [1, D]
    image_candidates_norm = F.normalize(image_features, dim=-1) # Shape: [1+Num_neg, D]

    # [1, D] @ [D, 1+Num_neg] => [1, 1+Num_neg]
    logits = torch.matmul(ques_feature_norm, image_candidates_norm.T) / temperature

    # CrossEntropyLoss (answer will be index 0)
    target = torch.zeros(1, dtype=torch.long, device=image_features.device)
    loss = F.cross_entropy(logits, target)
    return loss