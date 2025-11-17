# Malicious URL Detection Using Deep Learning

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![Lightning](https://img.shields.io/badge/Lightning-2.0+-792ee5.svg)](https://lightning.ai/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A comprehensive deep learning system for detecting and classifying malicious URLs into four categories: **Benign**, **Phishing**, **Malware**, and **Defacement**. This project implements multiple state-of-the-art architectures including Transformer, BiLSTM/GRU, and a novel Hybrid LSTM+GRU model.

## 📋 Table of Contents

- [Features](#-features)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Data Acquisition](#-data-acquisition)
- [Training](#-training)
- [Inference](#-inference)
- [Model Architectures](#-model-architectures)
- [Project Structure](#-project-structure)
- [Results](#-results)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)
- [References](#-references)

## ✨ Features

### 🎯 Core Capabilities
- **Multi-class URL Classification**: Classify URLs into 4 categories (Benign, Phishing, Malware, Defacement)
- **Multiple Model Architectures**: 
  - Transformer Encoder
  - Bidirectional LSTM/GRU
  - **Hybrid LSTM+GRU** (novel architecture with multiple fusion methods)
- **Automatic Data Acquisition**: Fetch data from multiple sources (Kaggle, URLhaus, OpenPhish, Tranco)
- **Comprehensive Evaluation**: Automatic generation of confusion matrices, training curves, and classification reports

### 🔧 Technical Features
- **PyTorch Lightning**: Modern training framework with automatic mixed precision
- **Stratified Data Splitting**: Ensures balanced class distribution across train/val/test sets
- **Character & Word-level Tokenization**: Flexible tokenization strategies
- **GPU Acceleration**: Full CUDA support for fast training
- **Model Checkpointing**: Automatic best model saving and early stopping
- **Visualization**: Automatic plot generation after training
- **Production Ready**: Batch inference, confidence scores, and CLI support

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended) or CPU
- 8GB+ RAM
- 10GB+ free disk space

### Step 1: Clone the Repository
```bash
git clone https://github.com/Haryanfe777/Malicious_url_classifier.git
cd url_classifier_4
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n url_classifier python=3.10
conda activate url_classifier
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Set Up Kaggle API (for data acquisition)
1. Go to [Kaggle Account Settings](https://www.kaggle.com/account)
2. Scroll to "API" section
3. Click "Create New Token" to download `kaggle.json`
4. Place `kaggle.json` in `~/.kaggle/` (Linux/Mac) or `C:\Users\<username>\.kaggle\` (Windows)

**Note**: For Google Colab users, see [COLAB_SETUP_GUIDE.md](COLAB_SETUP_GUIDE.md) for detailed setup instructions.

## 🏃 Quick Start

### 1. Acquire Training Data
```bash
python data_src/data_acquisition.py
```
This will:
- Download datasets from Kaggle, URLhaus, OpenPhish, and Tranco
- Clean and normalize URLs
- Balance classes
- Save to `final_dataset.csv`

### 2. Train a Model
```bash
# Train Transformer model
python train.py \
  --data_path final_dataset.csv \
  --model transformer \
  --tokenizer_type char \
  --batch_size 32 \
  --max_len 256 \
  --epochs 10 \
  --lr 2e-4

# Train BiRNN model
python train.py \
  --data_path final_dataset.csv \
  --model birnn \
  --tokenizer_type char \
  --rnn_type lstm \
  --batch_size 32 \
  --max_len 256 \
  --epochs 10 \
  --lr 1e-3 \
  --dropout 0.3

# Train Hybrid LSTM+GRU model
python train.py \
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

### 3. View Evaluation Plots
After training, plots are automatically generated. View them:

**In Colab:**
```python
from view_plots import view_plots

# View plots for your model
view_plots("lstm_birnn")  # Change to your model name
```

**Or manually:**
```python
from IPython.display import Image, display
from pathlib import Path

model_name = "lstm_birnn"
plot_dir = Path(f"checkpoints/{model_name}/plots")

# Display confusion matrix
if (plot_dir / f"{model_name}_confusion_matrix.png").exists():
    display(Image(str(plot_dir / f"{model_name}_confusion_matrix.png")))

# Display training curves
if (plot_dir / f"{model_name}_training_curves.png").exists():
    display(Image(str(plot_dir / f"{model_name}_training_curves.png")))
```

### 4. Run Inference
```python
from inference import load_model, load_tokenizer, predict

# Load model and tokenizer
tokenizer, _ = load_tokenizer('checkpoints/lstm_birnn/lstm_birnn_tokenizer.pt')
model = load_model('checkpoints/lstm_birnn/lstm_birnn-epoch=05-val_f1=0.9001.ckpt', 
                   model_type='birnn')

# Predict single URL
url = "example.com"
prediction = predict(url, model, tokenizer)
print(f"{url}: {prediction}")

# Predict with confidence scores
label, confidence, probs = predict(url, model, tokenizer, return_confidence=True)
print(f"Prediction: {label}")
print(f"Confidence: {confidence:.2%}")
print(f"All probabilities: {probs}")
```

## 📊 Data Acquisition

The data acquisition module fetches URLs from multiple sources:

| Source | Type | Label |
|--------|------|-------|
| Kaggle Dataset | Mixed | Multiple |
| URLhaus | Malware | Malware |
| OpenPhish | Phishing | Phishing |
| Tranco | Benign | Benign |

### Data Processing Pipeline
1. **URL Normalization**: Lowercase, remove protocol/www, trailing slashes
2. **IP Address Filtering**: Remove URLs with IP address hostnames
3. **Deduplication**: Remove duplicate URLs across sources
4. **Class Balancing**: Balance all classes to equal sample counts
5. **Validation**: Ensure data quality and required columns

### Running Data Acquisition
```bash
python data_src/data_acquisition.py
```

**Output**: `final_dataset.csv` with columns `['url', 'label']`

## 🎓 Training

### Command-Line Arguments

#### Required Arguments
- `--data_path`: Path to CSV file with columns `['url', 'label']`
- `--model`: Model type (`transformer`, `birnn`, or `hybrid`)

#### Model-Specific Arguments

**Transformer:**
```bash
--d_model 128          # Model dimension
--nhead 8              # Number of attention heads
--num_layers 3         # Number of transformer layers
--dim_ff 512           # Feedforward dimension
```

**BiRNN:**
```bash
--rnn_type lstm        # RNN type: 'lstm' or 'gru'
--embed_dim 128        # Embedding dimension
--hidden_dim 256       # Hidden dimension
--num_rnn_layers 2     # Number of RNN layers
--dropout 0.3          # Dropout rate
```

**Hybrid:**
```bash
--fusion_method concat # Fusion method: 'concat', 'add', or 'attention'
--embed_dim 128        # Embedding dimension
--hidden_dim 256       # Hidden dimension
--num_rnn_layers 2     # Number of RNN layers
--dropout 0.3          # Dropout rate
```

#### Common Arguments
```bash
--tokenizer_type char   # Tokenizer: 'char' or 'word'
--batch_size 32        # Batch size
--max_len 256          # Maximum sequence length
--epochs 10            # Number of epochs
--lr 1e-3              # Learning rate
```

### Training Features
- **Automatic Mixed Precision**: 16-bit training for faster convergence
- **Gradient Clipping**: Prevents gradient explosion
- **Early Stopping**: Stops training if validation F1 doesn't improve
- **Model Checkpointing**: Saves top 3 models based on validation F1
- **Learning Rate Scheduling**: Cosine annealing scheduler
- **Stratified Splitting**: Maintains class balance across splits

### Output Files
After training, you'll find:
- **Checkpoints**: `checkpoints/{model_name}/`
  - Best model: `{model_name}-epoch={epoch}-val_f1={f1}.ckpt`
  - Last model: `last.ckpt`
- **Tokenizer**: `checkpoints/{model_name}/{model_name}_tokenizer.pt`
- **Config**: `configs/config_{model_name}_{timestamp}.json`
- **Plots**: `checkpoints/{model_name}/plots/`
  - Training curves
  - Confusion matrices (normalized & raw)
  - Classification report

## 🔮 Inference

### Python API

#### Single URL Prediction
```python
from inference import load_model, load_tokenizer, predict

tokenizer, _ = load_tokenizer('checkpoints/lstm_birnn/lstm_birnn_tokenizer.pt')
model = load_model('checkpoints/lstm_birnn/lstm_birnn-epoch=05-val_f1=0.9001.ckpt', 
                   model_type='birnn')

# Simple prediction
prediction = predict("example.com", model, tokenizer)
print(prediction)  # Output: "Benign"

# With confidence scores
label, confidence, probs = predict("example.com", model, tokenizer, return_confidence=True)
print(f"Label: {label}")
print(f"Confidence: {confidence:.2%}")
print(f"Probabilities: {probs}")
```

#### Batch Prediction
```python
urls = ["google.com", "example.com", "suspicious-site.com"]
predictions = predict(urls, model, tokenizer)
for url, pred in zip(urls, predictions):
    print(f"{url}: {pred}")
```

#### Large Batch Inference
```python
from inference import predict_batch

urls = [...]  # Large list of URLs
predictions = predict_batch(urls, model, tokenizer, batch_size=64)
```

### Command-Line Interface
```bash
python inference.py \
  --checkpoint checkpoints/lstm_birnn/lstm_birnn-epoch=05-val_f1=0.9001.ckpt \
  --tokenizer checkpoints/lstm_birnn/lstm_birnn_tokenizer.pt \
  --model_type birnn \
  --urls "example.com" "google.com" \
  --confidence
```

## 🏗️ Model Architectures

### 1. Transformer Encoder
- **Architecture**: Multi-head self-attention with positional encoding
- **Best For**: Long sequences, complex patterns
- **Parameters**: ~2-5M (depending on configuration)
- **Speed**: Medium

**Key Features:**
- Positional encoding for sequence order
- Multi-head attention mechanism
- Feedforward networks with GELU activation
- CLS token pooling

### 2. Bidirectional LSTM/GRU
- **Architecture**: Bidirectional RNN (LSTM or GRU)
- **Best For**: Sequential patterns, moderate complexity
- **Parameters**: ~2-4M (depending on configuration)
- **Speed**: Fast

**Key Features:**
- Bidirectional processing (forward + backward)
- Packed sequences for efficiency
- CLS token pooling
- Configurable dropout

### 3. Hybrid LSTM+GRU (Novel)
- **Architecture**: Parallel LSTM and GRU branches with fusion
- **Best For**: Ensemble-like benefits, best of both worlds
- **Parameters**: ~4-6M (depending on fusion method)
- **Speed**: Medium

**Fusion Methods:**
- **Concat**: Concatenates outputs (hidden_dim * 4)
- **Add**: Element-wise addition (hidden_dim * 2)
- **Attention**: Multi-head attention fusion (hidden_dim * 2)

**Key Features:**
- Parallel LSTM and GRU processing
- Multiple fusion strategies
- Leverages complementary features from both architectures

## 📁 Project Structure

```
url_classifier_4/
│
├── data_src/                    # Data processing modules
│   ├── data_acquisition.py      # Fetch and clean data from multiple sources
│   ├── datamodule.py            # PyTorch Lightning DataModule
│   ├── dataset.py               # PyTorch Dataset implementation
│   └── custom_tokenizers.py     # Character and word-level tokenizers
│
├── model_src/                   # Model architectures
│   ├── transformer.py           # Transformer encoder model
│   ├── bilstm_gru.py            # Bidirectional LSTM/GRU model
│   └── hybrid_rnn.py            # Hybrid LSTM+GRU model
│
├── checkpoints/                 # Saved models (created after training)
│   └── {model_name}/
│       ├── {model_name}_tokenizer.pt
│       ├── {model_name}-epoch=XX-val_f1=X.XXXX.ckpt
│       └── plots/               # Evaluation plots
│
├── configs/                     # Training configurations (created after training)
│   └── config_{model_name}_{timestamp}.json
│
├── train.py                     # Main training script
├── inference.py                 # Inference utilities and CLI
├── visualize.py                 # Visualization utilities
│
├── requirements.txt              # Python dependencies
├── README.md                     # This file
└── COLAB_SETUP_GUIDE.md         # Google Colab setup guide
```

## 📈 Results

### Expected Performance
Based on typical training runs:

| Model | Accuracy | F1 Score | Training Time (GPU) |
|-------|----------|----------|---------------------|
| Transformer | ~88-92% | ~88-92% | ~30-45 min |
| BiLSTM | ~89-93% | ~89-93% | ~20-30 min |
| BiGRU | ~88-92% | ~88-92% | ~20-30 min |
| Hybrid (concat) | ~90-94% | ~90-94% | ~35-50 min |

**Note**: Actual performance depends on:
- Dataset size and quality
- Hyperparameters
- Hardware (GPU vs CPU)
- Training duration

### Evaluation Metrics
After training, you'll automatically get:
- **Confusion Matrix**: Per-class classification performance
- **Training Curves**: Loss, accuracy, and F1 over epochs
- **Classification Report**: Precision, recall, F1-score per class

## 🔧 Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory
```bash
# Reduce batch size
--batch_size 16  # or 8

# Use smaller model
--hidden_dim 128  # instead of 256
--d_model 64      # instead of 128
```

#### 2. Data Acquisition Fails
- Ensure Kaggle API credentials are set up correctly
- Check internet connection
- Verify data sources are accessible
- See logs in `data_acquisition.log`

#### 3. CUDA/cuDNN Warnings
These are **harmless warnings** common in Colab/GPU environments. Training will proceed normally.

#### 4. Model Summary Warning (16-mixed precision)
This is **expected** - PyTorch Lightning's summary doesn't fully support mixed precision display, but training works perfectly.

#### 5. Tokenizer/Model Mismatch
**Always use matching tokenizer and model**:
- If checkpoint is `lstm_birnn-*.ckpt` → use `lstm_birnn_tokenizer.pt` and `model_type='birnn'`
- If checkpoint is `transformer-*.ckpt` → use `transformer_tokenizer.pt` and `model_type='transformer'`
- If checkpoint is `hybrid_concat-*.ckpt` → use `hybrid_concat_tokenizer.pt` and `model_type='hybrid'`

For more troubleshooting, see [COLAB_SETUP_GUIDE.md](COLAB_SETUP_GUIDE.md).

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup
```bash
# Install development dependencies
pip install -r requirements.txt

# Run tests (if available)
pytest

# Format code
black .

# Lint code
flake8 .
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📚 References

### Papers
- **Attention Is All You Need** (Vaswani et al., 2017) - Transformer architecture
- **Long Short-Term Memory** (Hochreiter & Schmidhuber, 1997) - LSTM
- **Learning Phrase Representations using RNN Encoder-Decoder** (Cho et al., 2014) - GRU

### Datasets
- [Kaggle Malicious URLs Dataset](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset)
- [URLhaus](https://urlhaus.abuse.ch/) - Malware URLs
- [OpenPhish](https://openphish.com/) - Phishing URLs
- [Tranco](https://tranco-list.eu/) - Top websites (benign)

### Libraries
- [PyTorch](https://pytorch.org/)
- [PyTorch Lightning](https://lightning.ai/)
- [TorchMetrics](https://torchmetrics.readthedocs.io/)

## 🙏 Acknowledgments

- Thanks to all data providers (Kaggle, URLhaus, OpenPhish, Tranco)
- PyTorch Lightning team for the excellent framework
- Open source community for tools and libraries

## 📞 Support

For issues, questions, or contributions:
- Open an issue on GitHub
- Check [COLAB_SETUP_GUIDE.md](COLAB_SETUP_GUIDE.md) for Colab-specific help
- Review troubleshooting section above

---

**Made with ❤️ for cybersecurity and deep learning**

