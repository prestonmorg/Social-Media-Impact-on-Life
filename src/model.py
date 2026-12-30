import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import NUM_COLS

class SCNN(nn.Module):
    def __init__(self, cat_cardinalities, num_cont_feaures=len(NUM_COLS), num_classes=3):
        super().__init__()

        # Here we determine the embedding dimensions for each categorical column.
        emb_dims = [min(50, (c + 1) // 2) for c in cat_cardinalities]
        self.embeddings = nn.ModuleList([
            nn.Embedding(cardinality, dim)
            for cardinality, dim in zip(cat_cardinalities, emb_dims)
        ])

        total_dim = num_cont_feaures + sum(emb_dims)

        self.block1 = nn.Sequential(
            nn.Linear(total_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.block2 = nn.Sequential(
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        # We finish with the output layer that determines the classes we have.
        self.classified = nn.Linear(32, num_classes)

    def forward(self, x_cont, x_cat):
        emb_outs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_emb = torch.cat(emb_outs, dim=1)

        x = torch.cat([x_cont, x_emb], dim=1)
        
        x = self.block1(x)
        x = self.block2(x)

        return self.classifier(x)

