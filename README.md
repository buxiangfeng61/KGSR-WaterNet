KGSR-WaterNet

KGSR-WaterNet: A Knowledge-Driven Framework for Multi-Indicator Water Quality Prediction via Signed Relation Modeling

KGSR-WaterNet implements the framework described in the manuscript "KGSR-WaterNet: A Knowledge-Driven Framework for Multi-Indicator Water Quality Prediction via Signed Relation Modeling." The model converts water-environment knowledge into signed relationships and injects those relationships into temporal state updates for the joint prediction of seven water quality indicators.

The complete forecasting path is:

Water-environment knowledge sources
    -> structured five-tuple extraction
    -> typed water-environment knowledge graph
    -> D-SBERT domain-semantic node representations
    -> R-ResGAT relation-aware graph representations
    -> WQSim knowledge-domain signed relationships

Chronological water quality observations
    -> PCC
    -> WGRA
    -> derivative DTW
    -> signed data-domain relationships

Knowledge-domain relationships + data-domain relationships
    -> Signed Gated Fusion
    -> positive and negative relationship channels
    -> CNN-SR-LSTM-Attention
    -> simultaneous prediction of WT, pH, DO, CODMn, TN, EC, and NTU


---

1. Main Components

1.1 D-SBERT

D-SBERT uses the genuine SentenceTransformer backbone:

sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

For every graph entity, the input text is built from:

entity name + entity type + one-hop relationship context

The backbone is then fine-tuned with graph-relationship-guided contrastive learning. Directly connected entities and validated mechanism-path endpoints are treated as positive pairs. The fine-tuned model produces one 384-dimensional semantic vector for each of the 1,424 graph entities.

1.2 R-ResGAT

R-ResGAT learns graph structure with:

- 33 distinct relationship types;
- trainable relationship embeddings;
- relationship-aware attention;
- relationship-specific message transformations;
- gated residual updates;
- typed link prediction with negative sampling.

1.3 WQSim

WQSim combines:

- semantic-structural cosine similarity;
- signed mechanism-path similarity;
- a learned pair-specific fusion coefficient.

It produces the signed knowledge-domain relationship matrix used by the downstream fusion module.

1.4 PCC, WGRA, and DDTW

The data-domain relationship matrix is calculated only from the chronological training partition. It combines:

- Pearson correlation coefficient (PCC);
- weighted gray relational analysis (WGRA);
- derivative dynamic time warping (DDTW).

PCC supplies relationship direction. WGRA and DDTW supply nonlinear relationship strength.

1.5 Signed Gated Fusion

Signed Gated Fusion receives, for each indicator pair:

knowledge-domain relationship
+ data-domain relationship
+ absolute difference between the two

It learns an adaptive pairwise gate, produces a fused signed matrix, and separates that matrix into positive and negative channels.

1.6 CNN-SR-LSTM-Attention

The forecasting network contains:

- indicator-wise one-dimensional temporal convolution;
- signed positive and negative relationship transformations;
- a signed relationship gate inside SR-LSTM;
- temporal attention;
- a fully connected seven-indicator output layer.

---

2. Data and Configuration

2.1 Water Quality Data

The water quality file is:

data/water_quality/guanting_reservoir_2023.csv

The model predicts seven indicators in this fixed order:

1. water temperature (WT);
2. pH;
3. dissolved oxygen (DO);
4. permanganate index (CODMn);
5. total nitrogen (TN);
6. electrical conductivity (EC);
7. turbidity (NTU).

The file contains 2,118 chronological observations. The code uses the first 80 percent for training and the final 20 percent for testing:

Training rows: 1,694
Test rows: 424
Training windows: 1,670
Test windows: 424
Training/test target overlap: 0

The scaler, PCC, WGRA, and DDTW are fitted or calculated only from the training rows. The code does not fit any data statistic on the test partition.

2.2 Knowledge Graph

The graph files are stored in:

data/knowledge_graph/

The loader validates the following graph properties:

| Property | Value |
|---|---:|
| Entities | 1,424 |
| Relationship instances | 3,290 |
| Distinct entity pairs | 2,759 |
| Relationship types | 33 |
| Connected components | 1 |
| Isolated nodes | 0 |

The graph uses integer relationship IDs from 0 through 32. The implementation does not replace the graph with a seven-node correlation graph, and it does not assign one shared edge type to every edge.

2.3 Default Training Settings

The default configuration file is:

config/kgsr_waternet.yaml

Important settings are:

| Setting | Value |
|---|---:|
| Chronological training ratio | 0.80 |
| Chronological test ratio | 0.20 |
| Input sequence length | 24 |
| Forecast horizon | 1 |
| Batch size | 32 |
| D-SBERT fine-tuning epochs | 3 |
| Independent forecasting runs | 5 |
| Forecasting epochs per run | 100 |
| First run seed | 42 |
| Forecasting learning rate | 0.001 |
| Contrastive-loss weight | 0.02 |
| Link-loss weight | 0.02 |

The five run seeds are 42, 43, 44, 45, and 46.

---

3. Repository Layout

KGSR-WaterNet-Model/
|-- config/
|   `-- kgsr_waternet.yaml
|-- data/
|   |-- knowledge_graph/
|   `-- water_quality/
|-- external/
|   `-- llamafactory/
|       |-- config/
|       `-- data/
|-- scripts/
|   |-- check_environment.py
|   |-- download_d_sbert_backbone.py
|   |-- generate_node_embeddings.py
|   `-- train_d_sbert.py
|-- src/kgsr_waternet/
|   |-- data_domain_relations.py
|   |-- data_pipeline.py
|   |-- d_sbert.py
|   |-- evaluation.py
|   |-- knowledge_graph.py
|   |-- runtime.py
|   |-- training.py
|   `-- models/
|       |-- kgsr_waternet.py
|       |-- r_resgat.py
|       |-- sgf.py
|       |-- sr_lstm.py
|       `-- wqsim.py
|-- install_dependencies.sh
|-- requirements-server.txt
|-- requirements.txt
|-- run_training.bat
|-- run_training.sh
|-- train.py
`-- README.md

---

4. System Requirements

4.1 Recommended Environment

A tested server environment is:

- Ubuntu 22.04;
- Python 3.11;
- NVIDIA GPU;
- CUDA-enabled PyTorch;
- at least 16 GB system memory;
- at least 4 GB free disk space before dependency and model downloads.

The code can fall back to CPU, but D-SBERT fine-tuning and five independent forecasting runs are substantially faster on a GPU.

4.2 Verify the GPU Before Installation

Run:

nvidia-smi

Then verify PyTorch:

python -c "import torch; print('torch=', torch.__version__); print('cuda=', torch.cuda.is_available()); print('gpu=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

A correct GPU environment should report cuda=True and the installed GPU name.

---

5. Detailed Linux Training Procedure

This section provides the complete procedure from downloading the repository to obtaining the five-run result files.

Step 1: Download the Repository

git clone https://github.com/buxiangfeng61/KGSR-WaterNet-Model.git
cd KGSR-WaterNet-Model

When using a downloaded ZIP file instead of Git:

unzip KGSR-WaterNet-Model.zip
cd KGSR-WaterNet-Model

All commands below must be executed from the repository root.

Step 2: Create a Dedicated Python Environment

Using Conda:

conda create -n kgsr-waternet python=3.11 -y
conda activate kgsr-waternet
python -m pip install --upgrade pip

Using venv:

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

Use the same environment every time the project is trained. Packages installed in another Conda or virtual environment are not automatically available here.

Step 3: Install CUDA-Enabled PyTorch

Install a PyTorch build that matches the server driver and CUDA environment. When the server image already includes a working CUDA-enabled PyTorch installation, keep that installation.

Verify again:

python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"

Do not continue with GPU training if torch.cuda.is_available() returns False unless CPU training is intentional.

Step 4: Install Project Dependencies

For a cloud server that already contains GPU-enabled PyTorch:

bash install_dependencies.sh

This script installs requirements-server.txt, which does not replace the existing PyTorch package.

For a clean environment in which all required packages must be installed:

python -m pip install -r requirements.txt

Previously installed packages that satisfy the version requirements are normally reported as Requirement already satisfied and are not reinstalled.

Step 5: Validate the Environment

python scripts/check_environment.py

The script prints the installed versions of PyTorch, Transformers, Sentence Transformers, and Hugging Face Hub. It also reports CUDA availability and the detected GPU.

Do not begin training until the script ends with:

Environment check passed.

Step 6: Download the SentenceTransformer Backbone

The largest required file is approximately 448 MiB. On Linux servers, the recommended method is a segmented parallel download with aria2.

Install aria2:

sudo apt-get update
sudo apt-get install -y aria2

Create the local model directory:

mkdir -p pretrained/paraphrase-multilingual-MiniLM-L12-v2

Download the large weight file with 16 parallel connections:

aria2c -c -x 16 -s 16 -k 1M \
  --file-allocation=none \
  --max-tries=0 \
  --retry-wait=5 \
  -d pretrained/paraphrase-multilingual-MiniLM-L12-v2 \
  -o model.safetensors \
  "https://hf-mirror.com/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/model.safetensors?download=true"

A successful download ends with OK. Some individual segmented requests may return HTTP 403 while other connections continue. The download should be considered complete only when the final aria2 summary reports OK.

Check the file:

ls -lh pretrained/paraphrase-multilingual-MiniLM-L12-v2/model.safetensors

The displayed size should be approximately 448 MiB.

When repeated 403 responses stop progress, continue with fewer connections:

aria2c -c -x 4 -s 4 -k 1M \
  --file-allocation=none \
  --max-tries=0 \
  --retry-wait=5 \
  -d pretrained/paraphrase-multilingual-MiniLM-L12-v2 \
  -o model.safetensors \
  "https://hf-mirror.com/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/model.safetensors?download=true"

The -c option continues a partial download. Do not delete a valid partial file unless the download is corrupted.

The project script will later download only the remaining small configuration and tokenizer files.

Step 7: Start the Complete Training Workflow

Run in the foreground so that every training message is visible:

HF_ENDPOINT=https://hf-mirror.com bash run_training.sh 2>&1 | tee train.log

When the standard Hugging Face endpoint is accessible:

bash run_training.sh 2>&1 | tee train.log

The script performs the following operations in order:

1. validates the Python environment and CUDA visibility;
2. validates the local SentenceTransformer directory;
3. downloads any missing small model, tokenizer, or pooling files;
4. fine-tunes D-SBERT for three epochs when no fine-tuned model is present;
5. creates embeddings for all 1,424 graph entities;
6. loads the 2,118 water quality observations;
7. performs the chronological 80/20 split;
8. fits the scaler only on the training rows;
9. calculates PCC, WGRA, and DDTW only from the training rows;
10. builds the signed data-domain relationship matrix;
11. loads the full typed knowledge graph;
12. trains KGSR-WaterNet for five independent runs;
13. trains each independent run for 100 epochs;
14. evaluates every run on the fixed test partition;
15. saves per-run predictions, metrics, model weights, and learned relationship matrices;
16. calculates the five-run mean and sample standard deviation with ddof=1.

Do not close the terminal during foreground training. Pressing Ctrl+C stops the current process.

Step 8: Interpret the D-SBERT Stage

The first training output looks like:

epoch=1/3 relation_pair_loss=... pairs=5518
epoch=2/3 relation_pair_loss=... pairs=5518
epoch=3/3 relation_pair_loss=... pairs=5518

These three epochs belong to D-SBERT domain fine-tuning. They are not the 100 forecasting epochs.

After this stage, the script saves:

artifacts/d_sbert/

It then creates:

artifacts/node_embeddings.npy
artifacts/node_embeddings.npy.json

The expected embedding shape is:

(1424, 384)

Step 9: Interpret the Data-Relationship Stage

Before forecasting run 1 begins, the program calculates PCC, WGRA, and DDTW. DDTW is evaluated for all 21 unique pairs among the seven indicators.

This stage is primarily CPU-bound. A terminal may appear quiet while a CPU core is fully occupied. The GPU may show low or moderate utilization during this stage. This behavior is normal.

Step 10: Interpret the 100-Epoch Forecasting Stage

Each independent run begins with a message similar to:

=== Independent run 1/5; seed=42; device=cuda ===

Training output looks like:

epoch=001/100 loss=... prediction=... contrastive=... link=...

The fields are:

- prediction: mean squared prediction loss on normalized targets;
- contrastive: relation-guided semantic loss;
- link: typed graph link-prediction loss;
- loss: weighted sum of the three terms.

The three raw components have different numerical scales. Final forecasting quality must be judged from test-set MAE, RMSE, and R2, not from one training-loss component alone.

Step 11: View the Result of the First Independent Run

After epoch 100 of run 1, the terminal prints the seven-indicator test metrics and then starts run 2.

To inspect the latest output in another terminal:

tail -n 120 train.log

To locate the first-run result files:

ls -lh results/run_01/
cat results/run_01/metrics.csv

Step 12: Monitor CPU and GPU Usage

GPU monitoring:

watch -n 1 nvidia-smi

Process monitoring:

pgrep -af "python.*train.py|run_training.sh"

CPU monitoring:

top -p $(pgrep -f "python.*train.py" | head -1)

A Python process with active CPU time, allocated GPU memory, or changing GPU utilization indicates that the program is still running.

Step 13: Finish and Confirm the Five-Run Summary

After all five runs finish, the program prints:

Five-run summary using sample standard deviation with ddof=1:

The final summary file is:

results/five_run_summary.csv

---

6. Stage-by-Stage Training Commands

The one-command workflow is recommended. The following commands are provided for users who need to execute and inspect each stage separately.

6.1 Environment Check

python scripts/check_environment.py

6.2 Download Missing SentenceTransformer Files

Standard endpoint:

python scripts/download_d_sbert_backbone.py

Mirror endpoint:

python scripts/download_d_sbert_backbone.py --endpoint https://hf-mirror.com

The downloader skips existing nonempty files and validates the local model after all required files are present.

6.3 Fine-Tune D-SBERT

python scripts/train_d_sbert.py --config config/kgsr_waternet.yaml

This command always retrains D-SBERT and replaces the existing fine-tuned D-SBERT directory.

6.4 Generate Graph Node Embeddings

python scripts/generate_node_embeddings.py --config config/kgsr_waternet.yaml

When a valid embedding cache already matches both the graph texts and the fine-tuned D-SBERT model, the cached embeddings are reused.

6.5 Run the Formal Five-Run Forecasting Experiment

PYTHONUNBUFFERED=1 python train.py --config config/kgsr_waternet.yaml 2>&1 | tee train.log

The training entry point always starts the five independent forecasting runs defined in the fixed configuration.

---

7. What Is Reused and What Is Recomputed

When run_training.sh is executed again:

| Stage | Behavior |
|---|---|
| Environment check | Always runs |
| Backbone validation | Always runs |
| Existing required backbone files | Skipped when valid |
| D-SBERT fine-tuning | Skipped when artifacts/d_sbert/modules.json exists |
| Node embedding command | Always called |
| Valid node embedding cache | Reused when model and graph digests match |
| PCC, WGRA, and DDTW | Recomputed for formal forecasting |
| Five independent forecasting runs | Recomputed |

To force D-SBERT retraining:

rm -rf artifacts/d_sbert
rm -f artifacts/node_embeddings.npy artifacts/node_embeddings.npy.json

To regenerate only node embeddings:

rm -f artifacts/node_embeddings.npy artifacts/node_embeddings.npy.json
python scripts/generate_node_embeddings.py --config config/kgsr_waternet.yaml

---

8. Background Training on a Remote Server

Foreground training is preferred when the terminal will remain open. When the SSH session may close, use:

nohup env HF_ENDPOINT=https://hf-mirror.com PYTHONUNBUFFERED=1 bash run_training.sh > train.log 2>&1 &

Check the process:

pgrep -af "run_training.sh|python.*train.py"

View the log:

tail -f train.log

Pressing Ctrl+C while viewing tail -f stops only the log display. It does not stop a process started with nohup.

---

9. Windows Training

Activate the intended Python environment, install the dependencies, and run:

run_training.bat

The Windows script performs the same main stages as the Linux script. The recommended aria2 command in Section 5 is intended for Linux servers. Windows users may use the built-in downloader:

python scripts\download_d_sbert_backbone.py

---

10. Output Files

10.1 Data-Domain Relationship Files

results/data_domain_relations/
|-- pcc.csv
|-- wgra.csv
|-- ddtw_distance.csv
|-- ddtw_similarity.csv
|-- nonlinear_relation.csv
`-- signed_data_relation.csv

10.2 Per-Run Files

Each run directory contains:

results/run_01/
|-- learned_outputs/
|-- metrics.csv
|-- model.pt
|-- predictions.csv
|-- run_information.json
|-- scaler.pkl
`-- training_history.csv

The same structure is created for run_02 through run_05.

10.3 Final Summary

results/five_run_summary.csv

For each indicator, this file reports:

- mean MAE;
- sample standard deviation of MAE;
- mean RMSE;
- sample standard deviation of RMSE;
- mean R2;
- sample standard deviation of R2.

---

11. LLaMAFactory and the Provided LLM Fine-Tuning Data

The large language model is used to extract structured water-environment knowledge and is not loaded during water quality forecasting.

The repository provides LLaMAFactory-compatible instruction-tuning data derived from knowledge extracted from 500 water-environment publications. The files are stored in:

external/llamafactory/data/

The dataset contains:

- 9,500 supervised fine-tuning records;
- 500 held-out test records;
- one complete 10,000-record file;
- dataset_info.json for LLaMAFactory dataset registration;
- a LoRA/SFT configuration file.

Each record follows the instruction, input, and output format. The target output is a standardized five-tuple containing the head entity, head entity type, relationship, tail entity, and tail entity type.

LLaMAFactory is available at:

https://github.com/hiyouga/LlamaFactory

A minimal setup is:

conda create -n we-llm python=3.11 -y
conda activate we-llm
git clone --depth 1 https://github.com/hiyouga/LlamaFactory.git
cd LlamaFactory
python -m pip install --upgrade pip
python -m pip install -e .

Return to the KGSR-WaterNet repository root and start LoRA supervised fine-tuning with:

llamafactory-cli train external/llamafactory/config/train_lora_sft.yaml

The extracted candidate five-tuples are normalized, deduplicated, checked for entity type and relationship direction, and reviewed before they are used to construct the typed water-environment knowledge graph.

---

12. Common Problems

12.1 CUDA Is Not Available

python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

Confirm that the installed PyTorch package includes CUDA support and is compatible with the server driver.

12.2 The Backbone Download Stops

Rerun the same aria2 command. The -c option continues the partial file. Use four connections instead of 16 when repeated HTTP 403 responses prevent progress.

12.3 D-SBERT Shows Three Epochs Instead of 100

The three epochs belong to D-SBERT domain fine-tuning. The five 100-epoch forecasting runs start after D-SBERT and node-embedding generation are complete.

12.4 The Terminal Appears Idle Before Run 1

The program is usually calculating DDTW for 21 indicator pairs. This stage is primarily CPU-bound.

12.5 The Terminal Output Is Delayed

Use unbuffered Python output:

PYTHONUNBUFFERED=1 python train.py --config config/kgsr_waternet.yaml 2>&1 | tee train.log

12.6 A Fine-Tuned D-SBERT Model Is Missing

python scripts/train_d_sbert.py --config config/kgsr_waternet.yaml

12.7 The Node Embedding Cache Does Not Match the Model or Graph

rm -f artifacts/node_embeddings.npy artifacts/node_embeddings.npy.json
python scripts/generate_node_embeddings.py --config config/kgsr_waternet.yaml

12.8 Training Was Suspended with Ctrl+Z

List suspended jobs:

jobs -l

Terminate the suspended job before restarting:

kill %1

Use the job number displayed by jobs -l.

---

13. Managing Generated Files

The following directories and files are created during local execution:

pretrained/
artifacts/
results/
outputs/
checkpoints/
*.log
*.aria2

To remove locally generated files:

rm -rf pretrained artifacts results outputs checkpoints
rm -f *.log
find . -type f -name "*.aria2" -delete
find . -type d -name "__pycache__" -prune -exec rm -rf {} +

Deleting pretrained/ requires the SentenceTransformer backbone to be downloaded again. Deleting artifacts/ requires D-SBERT to be fine-tuned again.

---

14. Citation

When using this repository, please cite the manuscript "KGSR-WaterNet: A Knowledge-Driven Framework for Multi-Indicator Water Quality Prediction via Signed Relation Modeling."
