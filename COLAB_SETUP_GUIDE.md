# Google Colab Setup Guide for URL Classifier

This guide will help you set up and run the Malicious URL Detection project on Google Colab without any trouble.

## Table of Contents
1. [Initial Setup](#initial-setup)
2. [Install Dependencies](#install-dependencies)
3. [Upload Project Files](#upload-project-files)
4. [Kaggle API Setup](#kaggle-api-setup)
5. [Data Acquisition](#data-acquisition)
6. [Training](#training)
7. [Inference](#inference)
8. [Troubleshooting](#troubleshooting)

---

## Initial Setup

### Step 1: Enable GPU Runtime
1. Go to **Runtime** → **Change runtime type**
2. Set **Hardware accelerator** to **GPU** (T4 is sufficient for you)
3. Click **Save**

### Step 2: Mount Google Drive (Optional but Recommended)
```python
from google.colab import drive
drive.mount('/content/drive')
```

This allows you to save checkpoints and datasets to your Drive.

---

## Install Dependencies

Run this cell to install all required packages:

```python
!pip install torch>=2.0.0 lightning>=2.0.0 torchmetrics>=1.0.0
!pip install pandas>=1.5.0 numpy>=1.23.0 scikit-learn>=1.3.0
!pip install requests>=2.28.0 kagglehub>=0.2.0 tranco>=0.7.0
```

**Note:** Colab already has most packages pre-installed, but this ensures you have the correct versions.

---

## Upload Project Files

### Option 1: Upload from GitHub (Recommended)
```python
!git clone https://github.com/yourusername/url_classifier_4.git
%cd url_classifier_4
```

### Option 2: Upload Files Manually
1. Click the **Files** icon in the left sidebar
2. Click **Upload** and select all project files
3. Or drag and drop files into the file browser

### Option 3: Upload from Google Drive
```python
# If you've saved the project to Drive
import shutil
shutil.copytree('/content/drive/MyDrive/url_classifier_4', '/content/url_classifier_4')
%cd url_classifier_4
```

---

## Kaggle API Setup

The data acquisition script requires Kaggle API credentials to download datasets.

### Step 1: Get Kaggle API Token
1. Go to [Kaggle.com](https://www.kaggle.com)
2. Click on your profile → **Account**
3. Scroll to **API** section
4. Click **Create New Token** - this downloads `kaggle.json`

### Step 2: Upload kaggle.json to Colab
```python
from google.colab import files
files.upload()  # Select kaggle.json when prompted
```

### Step 3: Set Up Kaggle Credentials
```python
import os
os.environ['KAGGLE_CONFIG_DIR'] = '/content'
!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json
```

**Security Note:** Never commit `kaggle.json` to public repositories!

---

## Data Acquisition

### Step 1: Run Data Acquisition Script
```python
!python data_src/data_acquisition.py
```

This will:
- Download data from Kaggle, URLhaus, OpenPhish, and Tranco
- Clean and normalize URLs
- Balance classes
- Save to `final_dataset.csv`

**Expected Time:** 5-15 minutes depending on network speed

### Step 2: Verify Dataset
```python
import pandas as pd
df = pd.read_csv('final_dataset.csv')
print(f"Total URLs: {len(df)}")
print(f"\nClass Distribution:")
print(df['label'].value_counts())
```

You should see balanced classes (approximately equal counts for each class).

### Step 3: Save to Drive (Optional)
```python
!cp final_dataset.csv /content/drive/MyDrive/
```

---

## Training

### Step 1: Basic Training Command
```python
!python train.py \
  --data_path final_dataset.csv \
  --model transformer \
  --tokenizer_type char \
  --batch_size 32 \
  --max_len 256 \
  --epochs 10 \
  --lr 2e-4
```

### Step 2: Train BiRNN Model
```python
!python train.py \
  --data_path final_dataset.csv \
  --model birnn \
  --tokenizer_type char \
  --rnn_type lstm \
  --batch_size 32 \
  --max_len 256 \
  --epochs 10 \
  --lr 1e-3 \
  --dropout 0.3
```

### Step 3: Train Hybrid LSTM+GRU Model
```python
!python train.py \
  --data_path final_dataset.csv \
  --model hybrid \
  --tokenizer_type char \
  --fusion_method concat \
  --batch_size 32 \
  --max_len 256 \
  --epochs 10 \
  --lr 1e-3 \
  --dropout 0.3
```

**Fusion Methods:**
- `concat`: Concatenates LSTM and GRU outputs (default, most common)
- `add`: Adds LSTM and GRU outputs element-wise
- `attention`: Uses attention mechanism to fuse outputs

### Step 4: Monitor Training
- Check the progress bar in Colab output
- View logs in `lightning_logs/` directory
- Checkpoints are saved in `checkpoints/` directory
- **After training completes**, plots and confusion matrix are automatically generated in `checkpoints/{model_name}/plots/`

### Step 5: View Evaluation Plots

After training completes, plots are automatically generated in `checkpoints/{model_name}/plots/`:
- **Training curves**: `{model_name}_training_curves.png` (loss, accuracy, F1 over epochs)
- **Confusion matrix (normalized)**: `{model_name}_confusion_matrix.png` (proportions)
- **Confusion matrix (raw counts)**: `{model_name}_confusion_matrix_raw.png` (actual counts)
- **Classification report**: `{model_name}_classification_report.txt` (detailed metrics)

#### Option 1: Use view_plots Utility (Recommended)

The easiest way to view all plots:

```python
from view_plots import view_plots

# View all plots for your model
view_plots("lstm_birnn")  # Change to your model name: "transformer", "hybrid_concat", etc.
```

This will:
- ✅ Check if plots exist
- ✅ Display confusion matrices
- ✅ Display training curves (if available)
- ✅ Show classification report
- ✅ Provide helpful messages if plots are missing
- ✅ Automatically search for CSV logs if training curves are missing

#### Option 2: Manual Viewing

If you prefer to view plots manually:

```python
from IPython.display import Image, display
from pathlib import Path

model_name = "lstm_birnn"  # Change to your model name
plot_dir = Path(f"checkpoints/{model_name}/plots")

# Display confusion matrix
cm_path = plot_dir / f"{model_name}_confusion_matrix.png"
if cm_path.exists():
    display(Image(str(cm_path)))
else:
    print(f"❌ Confusion matrix not found at: {cm_path}")

# Display training curves
tc_path = plot_dir / f"{model_name}_training_curves.png"
if tc_path.exists():
    display(Image(str(tc_path)))
else:
    print(f"⚠️  Training curves not found. This is normal if model was trained before CSVLogger was added.")

# Display raw confusion matrix
cm_raw_path = plot_dir / f"{model_name}_confusion_matrix_raw.png"
if cm_raw_path.exists():
    display(Image(str(cm_raw_path)))
```

#### Understanding Training Curves

**Note about Training Curves:**
- Training curves require CSV logs from training
- CSV logs are **automatically created** for models trained with the latest code (CSVLogger is enabled)
- If you see "Training curves not found", it means:
  - Model was trained before CSVLogger was added, OR
  - CSV logs are in a different location

**To get training curves:**
1. **Retrain your model** (CSV logs will be created automatically)
2. **Or check for existing CSV logs:**
   ```python
   from find_csv_logs import find_csv_logs
   find_csv_logs("lstm_birnn")  # Search for CSV logs
   ```

#### If Plots Are Missing

**Option A: Regenerate using utility (Easiest):**

```python
from view_plots import regenerate_plots
from pathlib import Path

# Find your checkpoint
model_name = "lstm_birnn"
checkpoint_dir = Path(f"checkpoints/{model_name}")
checkpoints = list(checkpoint_dir.glob("*.ckpt"))

# Get the best checkpoint (usually has 'val_f1' in name)
best_checkpoint = [c for c in checkpoints if "val_f1" in c.name or "best" in c.name]
if best_checkpoint:
    checkpoint_path = str(best_checkpoint[0])
    print(f"Using checkpoint: {checkpoint_path}")
    
    # Regenerate all plots
    regenerate_plots(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        data_path="final_dataset.csv",
        model_type="birnn",  # or "transformer" or "hybrid"
        tokenizer_type="char"
    )
else:
    print("No checkpoint found!")
```

**Option B: Regenerate manually:**

```python
from visualize import generate_evaluation_plots
from inference import load_model
from data_src.datamodule import URLDataModule
import lightning as L
from pathlib import Path

model_name = "lstm_birnn"
checkpoint_path = f"checkpoints/{model_name}/lstm_birnn-epoch=05-val_f1=0.9001.ckpt"  # Update path
data_path = "final_dataset.csv"

# Load model
model = load_model(checkpoint_path, model_type='birnn')

# Setup datamodule
dm = URLDataModule(
    data_path=data_path,
    tokenizer_type='char',
    batch_size=32,
    max_len=256
)
dm.prepare_data()
dm.setup()

# Create trainer (will search for CSV logs automatically)
trainer = L.Trainer()

# Generate plots
plots_dir = Path(f"checkpoints/{model_name}/plots")
plots_dir.mkdir(exist_ok=True)

generate_evaluation_plots(
    model=model,
    datamodule=dm,
    trainer=trainer,
    checkpoint_path=checkpoint_path,
    save_dir=plots_dir,
    model_name=model_name
)
```

### Step 6: Save Checkpoints to Drive
```python
!cp -r checkpoints/ /content/drive/MyDrive/
!cp -r configs/ /content/drive/MyDrive/
```

---

## Inference

### Step 1: Load Model and Tokenizer
```python
from inference import load_model, load_tokenizer, predict

# IMPORTANT: Tokenizer and model MUST match!
# If you trained lstm_birnn, use lstm_birnn_tokenizer.pt
# If you trained transformer, use transformer_tokenizer.pt

# Example 1: For LSTM BiRNN model
tokenizer, tok_type = load_tokenizer('checkpoints/lstm_birnn/lstm_birnn_tokenizer.pt')
model = load_model('checkpoints/lstm_birnn/lstm_birnn-epoch=05-val_f1=0.9001.ckpt', 
                   model_type='birnn')

# Example 2: For Transformer model
# tokenizer, tok_type = load_tokenizer('checkpoints/transformer/transformer_tokenizer.pt')
# model = load_model('checkpoints/transformer/transformer-epoch=09-val_f1=0.8500.ckpt', 
#                    model_type='transformer')

# Example 3: For Hybrid LSTM+GRU model
# tokenizer, tok_type = load_tokenizer('checkpoints/hybrid_concat/hybrid_concat_tokenizer.pt')
# model = load_model('checkpoints/hybrid_concat/hybrid_concat-epoch=05-val_f1=0.9000.ckpt', 
#                    model_type='hybrid')
```

### Step 2: Single URL Prediction
```python
url = "example.com"
prediction = predict(url, model, tokenizer)
print(f"URL: {url}")
print(f"Prediction: {prediction}")
```

### Step 3: Batch Prediction
```python
urls = ["example.com", "suspicious-site.com", "google.com"]
predictions = predict(urls, model, tokenizer)
for url, pred in zip(urls, predictions):
    print(f"{url}: {pred}")
```

### Step 4: Prediction with Confidence Scores
```python
url = "example.com"
label, confidence, probs = predict(url, model, tokenizer, return_confidence=True)
print(f"URL: {url}")
print(f"Prediction: {label}")
print(f"Confidence: {confidence:.2%}")
print("All probabilities:")
for class_name, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
    print(f"  {class_name}: {prob:.2%}")
```

---

## Troubleshooting

### Issue 1: "Kaggle dataset download failed"
**Solution:**
- Verify `kaggle.json` is uploaded correctly
- Check Kaggle API token hasn't expired
- Ensure you've accepted the dataset terms on Kaggle website

### Issue 2: "CUDA out of memory"
**Solutions:**
- Reduce batch size: `--batch_size 16` or `--batch_size 8`
- Use smaller model: reduce `--d_model`, `--hidden_dim`, or `--num_layers`
- Use mixed precision (already enabled by default)

### Issue 3: "Invalid IPv6 URL" or "ValueError in host_is_ip"
**Solution:**
- This has been fixed in the latest code - invalid URLs are now handled gracefully
- If you still see this error, update to the latest code version
- The function now skips invalid URLs instead of crashing

### Issue 4: "Missing classes after acquisition"
**Solution:**
- Check internet connection
- Verify all data sources are accessible
- Check logs in `data_acquisition.log` for specific errors

### Issue 5: "StratifiedShuffleSplit failed"
**Solution:**
- Ensure dataset has all 4 classes
- Check dataset isn't corrupted
- Verify minimum samples per class (should be > 100)

### Issue 6: "Tokenizer file not found"
**Solution:**
- Check checkpoint directory path
- Tokenizer should be in same directory as checkpoint
- Default location: `checkpoints/{model_name}/{model_name}_tokenizer.pt`

### Issue 7: Slow Data Loading
**Solutions:**
- Set `num_workers=0` in DataModule (Colab has issues with multiprocessing)
- Or use `num_workers=2` if you have persistent workers enabled

### Issue 8: "Runtime disconnected"
**Solution:**
- Colab disconnects after ~90 minutes of inactivity
- Keep clicking in the notebook periodically
- Or use Colab Pro for longer sessions

### Issue 9: "Training curves not found"
**What you see:**
```
⚠️ Training curves not found: checkpoints/lstm_birnn/plots/lstm_birnn_training_curves.png
```

**Causes:**
- Model was trained before CSVLogger was added (no CSV logs exist)
- CSV logs are in a different location
- Training curves generation failed silently

**Solutions:**
1. **Check for CSV logs:**
   ```python
   from find_csv_logs import find_csv_logs
   find_csv_logs("lstm_birnn")  # Replace with your model name
   ```

2. **Retrain your model** (recommended):
   - CSVLogger is now enabled automatically
   - Training curves will be generated for all future training runs
   - Just run training again with the same command

3. **Accept missing training curves:**
   - Confusion matrices and classification reports still work perfectly
   - Training curves are optional for evaluation
   - You can still evaluate model performance without them

**Note:** This is a one-time issue. All models trained after CSVLogger was added will have training curves automatically.

---

## Quick Start Script

Copy and paste this complete setup script:

```python
# ============================================
# COMPLETE SETUP SCRIPT FOR GOOGLE COLAB
# ============================================

# 1. Install dependencies
!pip install torch>=2.0.0 lightning>=2.0.0 torchmetrics>=1.0.0
!pip install pandas>=1.5.0 numpy>=1.23.0 scikit-learn>=1.3.0
!pip install requests>=2.28.0 kagglehub>=0.2.0 tranco>=0.7.0

# 2. Mount Google Drive (optional)
from google.colab import drive
drive.mount('/content/drive')

# 3. Upload kaggle.json (run this cell, then upload file)
from google.colab import files
files.upload()

# 4. Set up Kaggle credentials
import os
os.environ['KAGGLE_CONFIG_DIR'] = '/content'
!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

# 5. Clone or upload project (choose one)
# Option A: From GitHub
# !git clone https://github.com/yourusername/url_classifier_4.git
# %cd url_classifier_4

# Option B: Upload files manually via Colab file browser

# 6. Run data acquisition
!python data_src/data_acquisition.py

# 7. Train model (choose one)
# Option A: Transformer
# !python train.py \
#   --data_path final_dataset.csv \
#   --model transformer \
#   --tokenizer_type char \
#   --batch_size 32 \
#   --max_len 256 \
#   --epochs 10 \
#   --lr 2e-4

# Option B: BiRNN
!python train.py \
  --data_path final_dataset.csv \
  --model birnn \
  --tokenizer_type char \
  --rnn_type lstm \
  --batch_size 32 \
  --max_len 256 \
  --epochs 10 \
  --lr 1e-3 \
  --dropout 0.3

# Option C: Hybrid LSTM+GRU
# !python train.py \
#   --data_path final_dataset.csv \
#   --model hybrid \
#   --tokenizer_type char \
#   --fusion_method concat \
#   --batch_size 32 \
#   --max_len 256 \
#   --epochs 10 \
#   --lr 1e-3 \
#   --dropout 0.3

# 8. View evaluation plots
from view_plots import view_plots

# View all plots (confusion matrices, training curves, classification report)
view_plots("lstm_birnn")  # Change to your model name

# 9. Test inference
from inference import load_model, load_tokenizer, predict

# IMPORTANT: Use matching tokenizer and model!
# Adjust paths based on which model you trained
tokenizer, _ = load_tokenizer('checkpoints/lstm_birnn/lstm_birnn_tokenizer.pt')
model = load_model('checkpoints/lstm_birnn/lstm_birnn-epoch=05-val_f1=0.9001.ckpt', 
                   model_type='birnn')

# Test prediction
url = "example.com"
prediction = predict(url, model, tokenizer)
print(f"URL: {url} → {prediction}")
```

---

## Best Practices for Colab

1. **Save Frequently:** Copy important files to Drive regularly
2. **Use GPU:** Always enable GPU runtime for training
3. **Monitor Resources:** Check GPU/RAM usage in Colab's resource monitor
4. **Version Control:** Commit code to GitHub before running experiments
5. **Log Everything:** Check `data_acquisition.log` and `lightning_logs/` for debugging
6. **Small Batches:** Start with smaller batch sizes if you encounter memory issues
7. **Checkpoint Often:** Models are saved automatically, but verify checkpoints exist
8. **View Plots:** Use `view_plots()` utility to easily view all evaluation plots
9. **Check CSV Logs:** Training curves require CSV logs - they're created automatically now

---

## Performance Tips

1. **Use Mixed Precision:** Already enabled (16-mixed) - speeds up training 2-3x
2. **Persistent Workers:** Enabled by default - speeds up data loading
3. **Pin Memory:** Enabled by default - faster CPU→GPU transfer
4. **Gradient Clipping:** Enabled (val=1.0) - prevents training instability

---

## Expected Training Times (T4 GPU)

- **Transformer:** ~2-5 minutes per epoch (10 epochs = 20-50 minutes)
- **BiRNN:** ~1-3 minutes per epoch (10 epochs = 10-30 minutes)

**Note:** First epoch is slower due to initialization and compilation.

---

## Additional Resources

- **PyTorch Lightning Docs:** https://lightning.ai/docs/pytorch/
- **Kaggle API Docs:** https://www.kaggle.com/docs/api
- **Project README:** See README.md for detailed documentation

---

## Support

If you encounter issues not covered here:
1. Check the logs: `data_acquisition.log` and `lightning_logs/`
2. Review error messages carefully
3. Verify all dependencies are installed correctly
4. Ensure dataset is properly formatted

Good luck with your training! 🚀

