import math
import torch
import torch.nn as nn
import lightning as L
from torchmetrics import Accuracy, F1Score
# ===========================================================
#                 POSITIONAL ENCODING
# ===========================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


# ===========================================================
#                   URL TRANSFORMER MODEL
# ===========================================================
class URLTransformer(L.LightningModule):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_len: int = 256,
        num_classes: int = 4,
        lr: float = 2e-4,
        pad_token_id: int = 0,   # <-- IMPORTANT (from tokenizer)
        total_epochs: int = 10
    ):
        super().__init__()
        self.save_hyperparameters()
        self.pad_id = pad_token_id

        # ---- Embedding ----
        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=self.pad_id,
        )

        self.positional = PositionalEncoding(d_model, max_len=max_len)

        # ---- Transformer Encoder ----
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # ---- Classification Head ----
        self.classifier = nn.Linear(d_model, num_classes)

        # ---- Metrics ----
        self.loss_fn = nn.CrossEntropyLoss()
        self.acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.f1 = F1Score(task="multiclass", num_classes=num_classes, average="macro")

    # -------------------------------------------------------
    #                     FORWARD PASS
    # -------------------------------------------------------
    def forward(self, x):
        """
        x: LongTensor, shape: (batch, seq_len)
        Expect x[:, 0] to be <cls> token.
        """

        # 1. Embed tokens
        emb = self.embedding(x) * math.sqrt(self.hparams.d_model)

        # 2. Add positional encodings
        emb = self.positional(emb)

        # 3. Build padding mask: True where padding exists
        padding_mask = (x == self.pad_id)   # shape: (batch, seq)

        # 4. Transformer Encoder
        encoded = self.encoder(
            emb,
            src_key_padding_mask=padding_mask,
        )

        # 5. CLS Pooling (use the first token)
        cls_vec = encoded[:, 0, :]   # shape: (batch, d_model)

        # 6. Classifier
        logits = self.classifier(cls_vec)
        return logits

    # -------------------------------------------------------
    #               TRAIN / VAL / TEST STEPS
    # -------------------------------------------------------
    def training_step(self, batch, batch_idx):
        x, y, _ = batch  # <-- The fix
        logits = self(x)
        loss = self.loss_fn(logits, y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y, _ = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)

        preds = torch.argmax(logits, dim=1)
        self.acc(preds, y)
        self.f1(preds, y)

        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", self.acc, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_f1", self.f1, prog_bar=True, on_step=False, on_epoch=True)

    def test_step(self, batch, batch_idx):
        x, y, _ = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)

        preds = torch.argmax(logits, dim=1)
        self.acc(preds, y)
        self.f1(preds, y)

        self.log("test_loss", loss)
        self.log("test_acc", self.acc, on_step=False, on_epoch=True)
        self.log("test_f1", self.f1, on_step=False, on_epoch=True)

    # -------------------------------------------------------
    #          OPTIMIZER + COSINE DECAY LR SCHEDULER
    # -------------------------------------------------------
    def configure_optimizers(self):
            optimizer = torch.optim.AdamW(
                self.parameters(),
                lr=self.hparams.lr,
                weight_decay=0.01,
            )

            # --- START FIX ---
            
            # Access the max_epochs from the trainer
            # Use a fallback (e.g., 10) in case self.trainer is not available
            t_max = self.trainer.max_epochs if self.trainer else 10
            
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.hparams.total_epochs, # <-- Use the hparam
                eta_min=self.hparams.lr / 50,
            )
            
            # --- END FIX ---

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
