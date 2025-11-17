import torch
import torch.nn as nn
import lightning as L
from torchmetrics import Accuracy, F1Score
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class URLHybridRNN(L.LightningModule):
    """
    Hybrid RNN model combining LSTM and GRU architectures.
    
    This model uses both LSTM and GRU layers in parallel and combines their
    outputs through concatenation and a fusion layer for improved performance.
    """
    
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.3,
        fusion_method: str = "concat",  # "concat", "add", "attention"
        lr: float = 1e-3,
        pad_token_id: int = 0,
        max_len: int = 256,
        total_epochs: int = 10,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.pad_id = pad_token_id
        self.fusion_method = fusion_method.lower()

        # Shared embedding layer
        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=self.pad_id,
        )

        # LSTM branch
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )

        # GRU branch
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )

        # Fusion layer based on method
        if fusion_method == "concat":
            # Concatenate LSTM and GRU outputs: (hidden_dim * 2) * 2 = hidden_dim * 4
            fusion_dim = hidden_dim * 4
        elif fusion_method == "add":
            # Add outputs: hidden_dim * 2
            fusion_dim = hidden_dim * 2
        elif fusion_method == "attention":
            # Use attention mechanism
            fusion_dim = hidden_dim * 2
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_dim * 2,
                num_heads=4,
                batch_first=True
            )
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}. Use 'concat', 'add', or 'attention'")

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(fusion_dim, num_classes)

        # Metrics
        self.loss_fn = nn.CrossEntropyLoss()
        self.acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.f1 = F1Score(task="multiclass", num_classes=num_classes, average="macro")

    def forward(self, x_padded, x_lengths):
        """
        Forward pass through hybrid LSTM+GRU model.
        
        Args:
            x_padded: Padded input sequences (batch, seq_len)
            x_lengths: Actual lengths of sequences (batch,)
            
        Returns:
            logits: Classification logits (batch, num_classes)
        """
        # Embedding
        emb = self.embedding(x_padded)  # (batch, seq, embed_dim)

        # Pack sequences for efficient RNN processing
        emb_packed = pack_padded_sequence(
            emb,
            x_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        # LSTM branch
        lstm_out_packed, _ = self.lstm(emb_packed)
        lstm_out, _ = pad_packed_sequence(
            lstm_out_packed,
            batch_first=True,
            total_length=self.hparams.max_len
        )  # (batch, seq, hidden_dim * 2)

        # GRU branch
        gru_out_packed, _ = self.gru(emb_packed)
        gru_out, _ = pad_packed_sequence(
            gru_out_packed,
            batch_first=True,
            total_length=self.hparams.max_len
        )  # (batch, seq, hidden_dim * 2)

        # CLS pooling (first token)
        lstm_cls = lstm_out[:, 0, :]  # (batch, hidden_dim * 2)
        gru_cls = gru_out[:, 0, :]    # (batch, hidden_dim * 2)

        # Fusion
        if self.fusion_method == "concat":
            fused = torch.cat([lstm_cls, gru_cls], dim=1)  # (batch, hidden_dim * 4)
        elif self.fusion_method == "add":
            fused = lstm_cls + gru_cls  # (batch, hidden_dim * 2)
        elif self.fusion_method == "attention":
            # Use LSTM output as query, GRU output as key/value
            query = lstm_cls.unsqueeze(1)  # (batch, 1, hidden_dim * 2)
            key_value = gru_cls.unsqueeze(1)  # (batch, 1, hidden_dim * 2)
            attn_out, _ = self.attention(query, key_value, key_value)
            fused = attn_out.squeeze(1)  # (batch, hidden_dim * 2)
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")

        # Dropout and classification
        fused = self.dropout(fused)
        logits = self.classifier(fused)  # (batch, num_classes)
        
        return logits

    def training_step(self, batch, batch_idx):
        x, y, x_lengths = batch
        logits = self(x, x_lengths)
        loss = self.loss_fn(logits, y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y, x_lengths = batch
        logits = self(x, x_lengths)
        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=1)
        self.acc(preds, y)
        self.f1(preds, y)
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", self.acc, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_f1", self.f1, prog_bar=True, on_step=False, on_epoch=True)

    def test_step(self, batch, batch_idx):
        x, y, x_lengths = batch
        logits = self(x, x_lengths)
        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=1)
        self.acc(preds, y)
        self.f1(preds, y)
        self.log("test_loss", loss)
        self.log("test_acc", self.acc, on_step=False, on_epoch=True)
        self.log("test_f1", self.f1, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=0.01,
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.hparams.total_epochs,
            eta_min=self.hparams.lr / 50,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }

