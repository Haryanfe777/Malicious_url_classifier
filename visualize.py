import argparse
import lightning as L
import torch
import os
import json
from pathlib import Path
from datetime import datetime

from data_src.datamodule import URLDataModule
from model_src.transformer import URLTransformer
from model_src.bilstm_gru import URLBiRNN
from model_src.hybrid_rnn import URLHybridRNN
from visualize import generate_evaluation_plots

from lightning.pytorch.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
)
from lightning.pytorch.loggers import CSVLogger

# ---------------------------------------------------------
# Argument Parser
# ---------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Train URL Classification Models")

    # Data
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--tokenizer_type", type=str, default="char",
                        choices=["char", "word"])

    # Model selection
    parser.add_argument("--model", type=str, default="transformer",
                        choices=["transformer", "birnn", "hybrid"])

    # Transformer hyperparameters
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--dim_ff", type=int, default=512)

    # RNN hyperparameters
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_rnn_layers", type=int, default=2)
    parser.add_argument("--rnn_type", type=str, default="lstm",
                        choices=["lstm", "gru"])
    parser.add_argument("--dropout", type=float, default=0.3)
    
    # Hybrid model hyperparameters
    parser.add_argument("--fusion_method", type=str, default="concat",
                        choices=["concat", "add", "attention"],
                        help="Fusion method for hybrid model (concat/add/attention)")

    # Training hyperparameters
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-4)

    return parser.parse_args()


# ---------------------------------------------------------
# Main training function
# ---------------------------------------------------------
def main():
    args = parse_args()
    
    # Save configuration for reproducibility
    config_dir = Path("configs")
    config_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    config_file = config_dir / f"config_{args.model}_{timestamp}.json"
    
    # Save all arguments
    with open(config_file, 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    print(f"Configuration saved to: {config_file}")

    # -----------------------------
    # DataModule
    # -----------------------------
    dm = URLDataModule(
        data_path=args.data_path,
        tokenizer_type=args.tokenizer_type,
        batch_size=args.batch_size,
        max_len=args.max_len,
    )

    # We call these explicitly so we can access tokenizer to get vocab_size/pad_id.
    dm.prepare_data()
    dm.setup()

    # Determine vocab size from tokenizer
    vocab_size = dm.tokenizer.vocab_size
    pad_id = dm.tokenizer.pad_id

    # -----------------------------
    # Choose Model
    # -----------------------------
    if args.model == "transformer":
        model = URLTransformer(
            vocab_size=vocab_size,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dim_feedforward=args.dim_ff,
            max_len=args.max_len,
            num_classes=4,
            lr=args.lr,
            pad_token_id=pad_id,
            total_epochs=args.epochs
        )
        model_name = "transformer"

    elif args.model == "hybrid":
        model = URLHybridRNN(
            vocab_size=vocab_size,
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_rnn_layers,
            num_classes=4,
            dropout=args.dropout,
            fusion_method=args.fusion_method,
            lr=args.lr,
            pad_token_id=pad_id,
            max_len=args.max_len,
            total_epochs=args.epochs
        )
        model_name = f"hybrid_{args.fusion_method}"

    else:  # BiRNN
        model = URLBiRNN(
            vocab_size=vocab_size,
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_rnn_layers,
            num_classes=4,
            dropout=args.dropout,
            lr=args.lr,
            rnn_type=args.rnn_type,
            pad_token_id=pad_id,
            max_len=args.max_len,
            total_epochs=args.epochs
        )
        model_name = f"{args.rnn_type}_birnn"

    # -----------------------------
    # Callbacks
    # -----------------------------
    early_stop = EarlyStopping(
        monitor="val_f1",
        mode="max",
        patience=3,
        min_delta=0.001,
    )

    # Create checkpoint directory
    checkpoint_dir = Path("checkpoints") / model_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        monitor="val_f1",
        mode="max",
        filename=f"{model_name}" + "-{epoch:02d}-{val_f1:.4f}",
        save_top_k=3,
        save_last=True,
    )

    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    # -----------------------------
    # CSV Logger for training curves
    # -----------------------------
    csv_logger = CSVLogger(
        save_dir="lightning_logs",
        name=model_name,
        version=None,  # Use timestamp-based versioning
    )

    # -----------------------------
    # Save tokenizer for inference (co-locate with checkpoint)
    # -----------------------------
    tokenizer_save_path = checkpoint_dir / f"{model_name}_tokenizer.pt"
    torch.save(
        {
            "stoi": dm.tokenizer.char2id if args.tokenizer_type == "char" else dm.tokenizer.word2id,
            "itos": dm.tokenizer.id2char if args.tokenizer_type == "char" else dm.tokenizer.id2word,
            "pad_id": dm.tokenizer.pad_id,
            "cls_id": dm.tokenizer.cls_id,
            "unk_id": dm.tokenizer.unk_id,
            "tokenizer_type": args.tokenizer_type,
            "vocab_size": vocab_size,
        },
        str(tokenizer_save_path),
    )
    print(f"Tokenizer saved to: {tokenizer_save_path}")

    # -----------------------------
    # Trainer
    # -----------------------------
    trainer = L.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices="auto",
        log_every_n_steps=10,
        callbacks=[early_stop, checkpoint_cb, lr_monitor],
        loggers=[csv_logger],  # Add CSV logger for training curves
        
        # Add important training configurations
        gradient_clip_val=1.0,  # Clip gradients to prevent explosion
        gradient_clip_algorithm="norm",  # Use gradient norm clipping
        
        # Precision and performance
        precision="16-mixed",  # Use mixed precision for speed (if GPU available)
        
        # Reproducibility
        deterministic=False,  # Set True for full reproducibility (slower)
        
        # Logging
        enable_progress_bar=True,
        enable_model_summary=True,
        
        # Validation
        val_check_interval=1.0,  # Validate after each epoch
        check_val_every_n_epoch=1,
    )

    # -----------------------------
    # Train
    # -----------------------------
    trainer.fit(model, dm)

    # -----------------------------
    # Test using best checkpoint
    # -----------------------------
    best_ckpt_path = checkpoint_cb.best_model_path
    
    if best_ckpt_path:
        print(f"\n{'='*60}")
        print(f"Testing best model: {best_ckpt_path}")
        print(f"Best validation F1: {checkpoint_cb.best_model_score:.4f}")
        print(f"{'='*60}\n")
        
        trainer.test(model, datamodule=dm, ckpt_path=best_ckpt_path)
    else:
        print("\nWarning: No best checkpoint found. Testing last model.")
        trainer.test(model, datamodule=dm)
    
    # -----------------------------
    # Generate Evaluation Plots
    # -----------------------------
    print(f"\n{'='*60}")
    print("Generating evaluation plots and confusion matrix...")
    print(f"{'='*60}\n")
    
    try:
        plots_dir = checkpoint_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        print(f"Plots directory: {plots_dir.absolute()}")
        
        # Ensure model is on CPU for visualization (to avoid device mismatches)
        if best_ckpt_path:
            print(f"Loading best checkpoint: {best_ckpt_path}")
        
        generate_evaluation_plots(
            model=model,
            datamodule=dm,
            trainer=trainer,
            checkpoint_path=best_ckpt_path if best_ckpt_path else None,
            save_dir=plots_dir,
            model_name=model_name
        )
        print(f"\n✅ Evaluation plots saved to: {plots_dir}")
        
        # Verify files were created
        expected_files = [
            plots_dir / f"{model_name}_confusion_matrix.png",
            plots_dir / f"{model_name}_confusion_matrix_raw.png",
            plots_dir / f"{model_name}_classification_report.txt"
        ]
        print("\nGenerated files:")
        for f in expected_files:
            if f.exists():
                size_kb = f.stat().st_size / 1024
                print(f"  ✅ {f.name} ({size_kb:.1f} KB)")
            else:
                print(f"  ❌ {f.name} (NOT FOUND)")
        
    except Exception as e:
        import traceback
        print(f"\n⚠️  Warning: Could not generate evaluation plots: {e}")
        print("\nFull error traceback:")
        traceback.print_exc()
        print("\nTraining completed successfully, but visualization failed.")
        print("You can regenerate plots later using:")
        print(f"  from view_plots import regenerate_plots")
        print(f"  regenerate_plots('{model_name}', '{best_ckpt_path}', 'final_dataset.csv', '{args.model if args.model != 'hybrid' else 'birnn'}')")
    
    # Log final test results
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"Model: {model_name}")
    print(f"Tokenizer: {args.tokenizer_type}")
    print(f"Best checkpoint: {best_ckpt_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
