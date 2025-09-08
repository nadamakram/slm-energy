# SLM Energy News Classification

A machine learning project for multi-label classification of renewable energy news articles using fine-tuned Small Language Models (SLMs). This project fine-tunes Qwen2.5-1.5B-Instruct to classify energy news articles into multiple categories such as Solar, Wind Power, Storage, Hydropower, and more.

## Overview

This project addresses the challenge of automatically categorizing renewable energy news articles using natural language processing. The model is trained to extract structured information from news articles, including:

- **Story Category**: Multi-label classification across 35+ energy categories

### Supported Categories

The model can classify articles into the following energy categories:
- Solar, Wind Power, Wind, Hydropower, Geothermal
- Storage, Bioenergy, Biomass, Hydrogen
- Utility Integration, Infrastructure, Grid Scale
- Community Solar, Rooftop, Off-Grid, Onshore, Offshore
- Microgrids, DER (Distributed Energy Resources)
- Energy Efficiency, O&M, Asset Management
- Project Development, Capacity, Monitoring
- Utility Scale, C&I (Commercial & Industrial)
- Regulations, Event Coverage, News, Blogs
- Opinion & Commentary, Other

## Dataset

The project uses renewable energy news data from:
> Wang, Qiqing (2021), "Renewable energy incident detection using deep learning and natural language processing", Mendeley Data, V2, doi: 10.17632/72bsdzm2c4.2

**Dataset Statistics:**
- **Training samples**: ~5,000 articles
- **Validation samples**: 690 articles  
- **Language**: Primarily English (99.91%)
- **Format**: Multi-label classification (articles can have multiple categories)

## Project Structure

```
slm-energy/
├── data/
    ├── about.md                    # Dataset attribution
├── llama_factory/
│   ├── README.md                   # LlamaFactory documentation
│   └── news_finetune.yaml         # Training configuration
├── notebooks/
│   ├── eda.ipynb                  # Exploratory Data Analysis
│   ├── slm_finetuning.ipynb       # Model fine-tuning pipeline
│   └── eval.ipynb                 # Model evaluation and inference
├── docker-compose.yml             # vLLM serving configuration
├── requirements.txt               # Python dependencies
└── README.md
```

## Quick Start

### 1. Environment Setup

```bash
# Clone the repository
git clone <repository-url>
cd slm-energy

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation

The notebooks will automatically process the raw data:
- `eda.ipynb`: Analyzes data distribution and language detection
- `slm_finetuning.ipynb`: Converts data to fine-tuning format

### 3. Model Fine-tuning

Experiemnts are at the fine-tuning notebook:
```bash
jupyter notebook notebooks/slm_finetuning.ipynb
```

This will:
- Load Qwen2.5-1.5B-Instruct as the base model
- Apply LoRA (Low-Rank Adaptation) for efficient fine-tuning
- Train on the renewable energy news classification task
- Save the fine-tuned adapter

### 4. Model Evaluation

Experiemnts are at the evaluation notebook:
```bash
jupyter notebook notebooks/eval.ipynb
```

This provides:
- **Example-based accuracy**: Exact match between predicted and true label sets
- **Per-label performance matrix**: TP/FP/FN/TN for each category
- **Macro/Micro accuracy**: Overall performance metrics
- **Label normalization**: Handles variations 

### 5. Model Serving 

Deploy the model using vLLM for high-performance inference:

```bash
# Start vLLM server
docker-compose up -d

# The model will be available at http://localhost:8000
# Use OpenAI-compatible API for inference
```

## Model Architecture

- **Base Model**: Qwen2.5-1.5B-Instruct (1.5B parameters)
- **Fine-tuning Method**: LoRA (Low-Rank Adaptation)
- **Task**: Multi-label text classification
- **Input**: Raw news article text
- **Output**: JSON with story title and category labels

### Pre-trained Model

The fine-tuned model is available on Hugging Face: **[nadamakram/energy-model](https://huggingface.co/nadamakram/energy-model)**

**Model Performance:**
- **Final Loss**: 0.1931
- **Training Loss**: 0.2069 (final epoch)
- **Validation Loss**: 0.2033 (final epoch)

**Training Configuration:**
- Learning Rate: 0.0001
- Batch Size: 1 (effective batch size: 4 with gradient accumulation)
- Epochs: 3
- Optimizer: AdamW with cosine learning rate scheduling
- Warmup Ratio: 0.1

### Training Configuration

- **Max tokens**: 1024
- **Temperature**: 0.3 (for inference)
- **LoRA rank**: 8
- **GPU memory utilization**: 80%

### Experiment Tracking

All training experiments are tracked using **Weights & Biases (wandb)** for:
- Loss curves and metrics visualization
- Hyperparameter tracking
- Model performance monitoring
- Training progress logging

## Evaluation Metrics

The evaluation provides comprehensive performance analysis:

1. **Example-based Accuracy**: Percentage of articles where predicted labels exactly match true labels
2. **Per-label Accuracy**: Individual category performance with confusion matrix
3. **Macro Accuracy**: Average of per-label accuracies (treats all labels equally)
4. **Micro Accuracy**: Overall accuracy across all label decisions

### Interpreting Results

- **High example-based accuracy**: Model frequently gets entire label sets correct
- **Per-label TP/FP/FN/TN**: Identifies which categories are challenging
- **Macro vs Micro**: Reveals performance differences between frequent and rare labels

## Usage Examples

### Basic Inference

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Configuration
base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
torch_dtype = None  # Use default dtype

# Load base model and tokenizer
model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    device_map="auto",
    torch_dtype=torch_dtype
)
tokenizer = AutoTokenizer.from_pretrained(base_model_id)

# Load fine-tuned adapter
finetuned_model_id = "nadamakram/energy-model"  
model.load_adapter(finetuned_model_id)

def generate_response(messages):
    """Generate response for energy news classification"""
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    generated_ids = model.generate(
        model_inputs.input_ids,
        max_new_tokens=1024,
        do_sample=False, 
        top_k=None, 
        temperature=None, 
        top_p=None,
    )

    # Extract only the generated part (exclude input)
    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    return response

# Example usage
messages = [
    {"role": "system", "content": "You are a professional NLP data parser..."},
    {"role": "user", "content": "## Story:\nSolar panels installed on community center...\n\n## Task:\nExtract categories..."}
]

result = generate_response(messages)
print(result[0])  # JSON response with story_title and story_category
```

### API Inference (with vLLM)

```python
import requests

response = requests.post("http://localhost:8000/v1/completions", json={
    "model": "news-lora",
    "prompt": formatted_prompt,
    "max_tokens": 1000,
    "temperature": 0.3
})

result = response.json()
```

## Performance Considerations

- **GPU Requirements**: NVIDIA GPU with CUDA support recommended
- **Memory**: ~8GB VRAM for training, ~4GB for inference
- **Inference Speed**: ~100ms per article with vLLM serving
- **Batch Processing**: Supports parallel inference for multiple articles

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Dataset: Wang, Qiqing (2021) - Renewable energy incident detection using deep learning and natural language processing
- Base Model: Qwen2.5-1.5B-Instruct by Alibaba Cloud
- Framework: Hugging Face Transformers, vLLM

## Citation

If you use this project in your research, please cite:

```bibtex
@software{slm-energy-classification,
  title={SLM Energy News Classification},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/slm-energy}
}
```