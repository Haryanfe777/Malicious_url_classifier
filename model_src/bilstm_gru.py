import torch
import torch.nn as nn
import lightning as L
from torchmetrics import Accuracy, F1Score
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence



class URLBiRNN(L.LightningModule):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        rnn_type: str = "lstm",   # "lstm" or "gru"
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.3,  # Configurable dropout
        lr: float = 1e-3,
        pad_token_id: int = 0,
        max_len: int = 256,
        total_epochs: int = 10,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.pad_id = pad_token_id

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=self.pad_id,
        )

        if rnn_type.lower() == "gru":
            self.rnn = nn.GRU(
                embed_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
            )
        else:
            self.rnn = nn.LSTM(
                embed_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
            )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

        self.loss_fn = nn.CrossEntropyLoss()
        self.acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.f1 = F1Score(task="multiclass", num_classes=num_classes, average="macro")

    def forward(self, x_padded, x_lengths):
        emb = self.embedding(x_padded)              # (batch, seq, embed_dim)

        emb_packed = pack_padded_sequence(
            emb, 
            x_lengths.cpu(), # lengths must be on CPU
            batch_first=True, 
            enforce_sorted=False
        )
        rnn_out_packed, _ = self.rnn(emb_packed)

        rnn_out, _ = pad_packed_sequence(
            rnn_out_packed, 
            batch_first=True,
            total_length=self.hparams.max_len # Pad back to max_len
        )          # (batch, seq, hidden*2)

        # CLS pooling (first token)
        cls_vec = rnn_out[:, 0, :]           # (batch, hidden*2)
        cls_vec = self.dropout(cls_vec)

        logits = self.classifier(cls_vec)    # (batch, num_classes)
        return logits

    def training_step(self, batch, batch_idx):
        x, y, x_lengths = batch  # <-- The fix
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
