import torch
import torch.nn as nn

class MultiTeacherAttention(nn.Module):
    """
    Attention-weighted multi-teacher aggregation.
    Implements Eq. 4 from the manuscript.
    """
    def __init__(self, student_dim, teacher_dims, hidden_dim=512):
        super().__init__()
        self.W_Q = nn.Linear(student_dim, hidden_dim)
        
        # Shared projection matrices for keys and values across teachers
        self.W_K = nn.ModuleList([nn.Linear(d, hidden_dim) for d in teacher_dims])
        self.W_V = nn.ModuleList([nn.Linear(d, hidden_dim) for d in teacher_dims])
        
        self.hidden_dim = hidden_dim

    def forward(self, student_feat, teacher_feats):
        # student_feat: (B, C_s)
        # teacher_feats: List of (B, C_t) tensors
        
        q = self.W_Q(student_feat) # (B, hidden_dim)
        q = q.unsqueeze(1) # (B, 1, hidden_dim)
        
        keys = []
        values = []
        for i, t_feat in enumerate(teacher_feats):
            k = self.W_K[i](t_feat).unsqueeze(1) # (B, 1, hidden_dim)
            v = self.W_V[i](t_feat).unsqueeze(1)
            keys.append(k)
            values.append(v)
            
        keys = torch.cat(keys, dim=1) # (B, num_teachers, hidden_dim)
        values = torch.cat(values, dim=1) # (B, num_teachers, hidden_dim)
        
        # Scaled dot-product attention
        scores = torch.bmm(q, keys.transpose(1, 2)) / (self.hidden_dim ** 0.5)
        alpha = torch.softmax(scores, dim=-1) # (B, 1, num_teachers)
        
        # Aggregated values (for feature distillation)
        agg_features = torch.bmm(alpha, values).squeeze(1) # (B, hidden_dim)
        
        return alpha, agg_features