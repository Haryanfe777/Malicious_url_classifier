"""
Utility script to view evaluation plots in Colab or local environment.
This script helps diagnose and display plots even if they weren't generated during training.
"""

import os
from pathlib import Path
from IPython.display import Image, display, HTML

def view_plots(model_name="lstm_birnn", checkpoints_dir="checkpoints"):
    """
    View evaluation plots for a trained model.
    
    Args:
        model_name: Name of the model (e.g., "lstm_birnn", "transformer", "hybrid_concat")
        checkpoints_dir: Base directory for checkpoints (default: "checkpoints")
    """
    plot_dir = Path(checkpoints_dir) / model_name / "plots"
    
    print(f"{'='*60}")
    print(f"Checking for plots: {plot_dir}")
    print(f"{'='*60}\n")
    
    # Check for CSV logs if training curves are missing
    training_curves_path = plot_dir / f"{model_name}_training_curves.png"
    if not training_curves_path.exists():
        print("💡 Training curves not found. Checking for CSV logs...")
        from find_csv_logs import find_csv_logs
        csv_logs = find_csv_logs(model_name)
        if csv_logs:
            print(f"\n✅ Found CSV logs! You can regenerate plots with training curves:")
            print(f"   from view_plots import regenerate_plots")
            print(f"   # Find your checkpoint first, then:")
            print(f"   regenerate_plots('{model_name}', 'checkpoint_path.ckpt', 'final_dataset.csv', 'birnn')")
        print()
    
    # Check if directory exists
    if not plot_dir.exists():
        print(f"❌ Plots directory not found: {plot_dir}")
        print(f"\nAvailable checkpoint directories:")
        checkpoint_base = Path(checkpoints_dir)
        if checkpoint_base.exists():
            dirs = [d.name for d in checkpoint_base.iterdir() if d.is_dir()]
            if dirs:
                for d in dirs:
                    print(f"  - {d}")
            else:
                print("  (none found)")
        else:
            print(f"  Checkpoints directory '{checkpoints_dir}' doesn't exist")
        return False
    
    # List all files in plots directory
    all_files = list(plot_dir.glob("*"))
    png_files = [f for f in all_files if f.suffix == '.png']
    txt_files = [f for f in all_files if f.suffix == '.txt']
    
    print(f"✅ Plots directory found!")
    print(f"\nFound files:")
    print(f"  PNG files: {len(png_files)}")
    for f in png_files:
        size_kb = f.stat().st_size / 1024
        print(f"    - {f.name} ({size_kb:.1f} KB)")
    print(f"  Text files: {len(txt_files)}")
    for f in txt_files:
        print(f"    - {f.name}")
    
    # Display confusion matrix
    cm_path = plot_dir / f"{model_name}_confusion_matrix.png"
    if cm_path.exists():
        print(f"\n{'='*60}")
        print("📊 Confusion Matrix (Normalized)")
        print(f"{'='*60}")
        try:
            display(Image(str(cm_path)))
        except Exception as e:
            print(f"Error displaying image: {e}")
            print(f"File path: {cm_path.absolute()}")
    else:
        print(f"\n❌ Confusion matrix not found: {cm_path}")
    
    # Display training curves
    tc_path = plot_dir / f"{model_name}_training_curves.png"
    if tc_path.exists():
        print(f"\n{'='*60}")
        print("📈 Training Curves")
        print(f"{'='*60}")
        try:
            display(Image(str(tc_path)))
        except Exception as e:
            print(f"Error displaying image: {e}")
            print(f"File path: {tc_path.absolute()}")
    else:
        print(f"\n❌ Training curves not found: {tc_path}")
    
    # Display raw confusion matrix
    cm_raw_path = plot_dir / f"{model_name}_confusion_matrix_raw.png"
    if cm_raw_path.exists():
        print(f"\n{'='*60}")
        print("📊 Confusion Matrix (Raw Counts)")
        print(f"{'='*60}")
        try:
            display(Image(str(cm_raw_path)))
        except Exception as e:
            print(f"Error displaying image: {e}")
    else:
        print(f"\n⚠️  Raw confusion matrix not found: {cm_raw_path}")
    
    # Display classification report
    report_path = plot_dir / f"{model_name}_classification_report.txt"
    if report_path.exists():
        print(f"\n{'='*60}")
        print("📄 Classification Report")
        print(f"{'='*60}")
        with open(report_path, 'r') as f:
            print(f.read())
    else:
        print(f"\n⚠️  Classification report not found: {report_path}")
    
    return True


def regenerate_plots(model_name, checkpoint_path, data_path="final_dataset.csv", 
                     model_type="birnn", tokenizer_type="char"):
    """
    Regenerate plots if they're missing.
    
    Args:
        model_name: Name of the model
        checkpoint_path: Path to model checkpoint
        data_path: Path to dataset CSV
        model_type: Type of model ("birnn", "transformer", "hybrid")
        tokenizer_type: Type of tokenizer ("char" or "word")
    """
    print(f"\n{'='*60}")
    print("Regenerating evaluation plots...")
    print(f"{'='*60}\n")
    
    try:
        from visualize import generate_evaluation_plots
        from inference import load_model
        from data_src.datamodule import URLDataModule
        import lightning as L
        import torch
        
        # Load model
        print(f"Loading model from: {checkpoint_path}")
        model = load_model(checkpoint_path, model_type=model_type)
        
        # Setup datamodule
        print(f"Setting up datamodule with data: {data_path}")
        dm = URLDataModule(
            data_path=data_path,
            tokenizer_type=tokenizer_type,
            batch_size=32,
            max_len=256
        )
        dm.prepare_data()
        dm.setup()
        
        # Create a dummy trainer, but try to find CSV logs from original training
        trainer = L.Trainer()
        
        # Try to find CSV logs from the original training run
        # CSV logs are saved in lightning_logs/{model_name}/version_X/metrics.csv
        csv_log_paths = []
        for log_base in [Path("lightning_logs"), Path("logs")]:
            if log_base.exists():
                # Look for model-specific logs
                model_logs = list(log_base.glob(f"{model_name}/**/metrics.csv"))
                csv_log_paths.extend(model_logs)
                # Also check for any recent logs
                all_logs = list(log_base.glob("**/metrics.csv"))
                csv_log_paths.extend(all_logs)
        
        # If we found CSV logs, create a CSVLogger pointing to the most recent one
        if csv_log_paths:
            csv_log_paths.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            most_recent_log = csv_log_paths[0]
            print(f"✅ Found CSV log from training: {most_recent_log}")
            # Create a CSVLogger that points to the same directory
            log_dir = most_recent_log.parent
            from lightning.pytorch.loggers import CSVLogger
            csv_logger = CSVLogger(save_dir=str(log_dir.parent), name=log_dir.parent.name)
            trainer = L.Trainer(loggers=[csv_logger])
        else:
            print("⚠️  No CSV logs found. Training curves will be empty.")
            print("   For future training runs, CSV logs will be created automatically.")
        
        # Generate plots
        plots_dir = Path("checkpoints") / model_name / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Generating plots in: {plots_dir}")
        generate_evaluation_plots(
            model=model,
            datamodule=dm,
            trainer=trainer,
            checkpoint_path=checkpoint_path,
            save_dir=plots_dir,
            model_name=model_name
        )
        
        print(f"\n✅ Plots regenerated successfully!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error regenerating plots: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) > 1:
        model_name = sys.argv[1]
    else:
        model_name = "lstm_birnn"
    
    print("Usage: view_plots(model_name)")
    print(f"Example: view_plots('{model_name}')")
    print("\nOr use in Colab:")
    print("from view_plots import view_plots")
    print(f"view_plots('{model_name}')")

