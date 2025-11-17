"""
Utility to find CSV logs from PyTorch Lightning training runs.
Run this to locate your training logs.
"""

from pathlib import Path

def find_csv_logs(model_name=None):
    """
    Find all CSV log files from PyTorch Lightning training.
    
    Args:
        model_name: Optional model name to filter by
    """
    print("="*60)
    print("Searching for CSV log files...")
    print("="*60)
    
    csv_logs = []
    search_paths = [
        Path("lightning_logs"),
        Path("logs"),
        Path("."),
    ]
    
    for base_path in search_paths:
        if base_path.exists():
            if model_name:
                pattern = f"**/{model_name}/**/metrics.csv"
            else:
                pattern = "**/metrics.csv"
            
            found = list(base_path.glob(pattern))
            csv_logs.extend(found)
    
    if csv_logs:
        print(f"\n✅ Found {len(csv_logs)} CSV log file(s):\n")
        csv_logs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        
        for i, log_path in enumerate(csv_logs, 1):
            size_kb = log_path.stat().st_size / 1024
            mtime = log_path.stat().st_mtime
            from datetime import datetime
            mtime_str = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
            
            print(f"{i}. {log_path}")
            print(f"   Size: {size_kb:.1f} KB")
            print(f"   Modified: {mtime_str}")
            
            # Try to read and show summary
            try:
                import pandas as pd
                df = pd.read_csv(log_path)
                print(f"   Columns: {', '.join(df.columns[:5])}{'...' if len(df.columns) > 5 else ''}")
                print(f"   Rows: {len(df)}")
                if 'epoch' in df.columns:
                    epochs = df['epoch'].dropna().unique()
                    print(f"   Epochs: {len(epochs)} ({min(epochs) if len(epochs) > 0 else 'N/A'}-{max(epochs) if len(epochs) > 0 else 'N/A'})")
            except Exception as e:
                print(f"   (Could not read: {e})")
            print()
        
        print("\nTo use these logs for training curves:")
        print("1. Make sure the log path matches your model name")
        print("2. Retrain with CSVLogger (already added to train.py)")
        print("3. Or manually copy metrics.csv to the expected location")
        
        return csv_logs
    else:
        print("\n❌ No CSV log files found!")
        print("\nPossible reasons:")
        print("1. Model was trained before CSVLogger was added")
        print("2. Training logs were deleted")
        print("3. Logs are in a different directory")
        print("\nSolution:")
        print("  - Retrain your model (CSVLogger is now enabled)")
        print("  - Training curves will be generated automatically")
        return []


if __name__ == "__main__":
    import sys
    
    model_name = sys.argv[1] if len(sys.argv) > 1 else None
    find_csv_logs(model_name)

