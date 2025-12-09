# Hướng Dẫn Sử Dụng - VLSI AI Research Project

## 📋 Mục Lục
1. [Giới thiệu](#giới-thiệu)
2. [Cài đặt](#cài-đặt)
3. [Cấu trúc Project](#cấu-trúc-project)
4. [Dataset](#dataset)
5. [Sử dụng](#sử-dụng)
6. [Training](#training)
7. [API Reference](#api-reference)

---

## Giới thiệu

Project nghiên cứu ứng dụng **Trí tuệ Nhân tạo** trong bài toán **sắp đặt/định tuyến vi mạch (VLSI)** sử dụng:
- **Thuật toán Tô màu Đồ thị** (Graph Coloring) cho layer assignment
- **Học Tăng cường Sâu** (Deep RL - DQN/PPO) cho cell placement

---

## Cài đặt

### Yêu cầu hệ thống
- Python 3.9+
- Windows/Linux/macOS
- RAM: 8GB+ (khuyến nghị 16GB cho benchmark lớn)
- GPU: Tùy chọn (CUDA cho training nhanh hơn)

### Bước 1: Clone project
```bash
cd c:\Users\Tran Huy\Downloads\Doann
```

### Bước 2: Tạo virtual environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# hoặc: source venv/bin/activate  # Linux/Mac
```

### Bước 3: Cài đặt dependencies
```bash
pip install -r requirements.txt

# Cài thêm PyTorch (cho DQN/GNN)
pip install torch torchvision

# Cài Streamlit (cho Web UI)
pip install streamlit
```

---

## Cấu trúc Project

```
Doann/
├── src/                          # Source code chính
│   ├── graph_parser.py           # Parse ISPD Bookshelf format
│   ├── verilog_parser.py         # Parse Verilog (OpenROAD)
│   ├── graph_coloring.py         # Thuật toán tô màu đồ thị
│   ├── gnn_encoder.py            # Graph Neural Network
│   ├── rl_environment.py         # Gymnasium environment
│   ├── dqn_agent.py              # DQN & PPO agents
│   └── visualizer.py             # Visualization tools
│
├── benchmarks/                   # Dataset benchmarks
│   ├── small_01/                 # 20 cells
│   ├── medium_01/                # 100 cells
│   ├── large_01/                 # 500 cells
│   └── ...
│
├── openroad_data/                # OpenROAD designs
│   └── flow/designs/src/
│       ├── gcd/                  # GCD circuit
│       ├── aes/                  # AES encryption
│       └── ...
│
├── train.py                      # Training script
├── app.py                        # Streamlit web app
├── generate_benchmarks.py        # Benchmark generator
└── requirements.txt
```

---

## Dataset

### 1. Synthetic Benchmarks (ISPD Format)

Đã tạo sẵn 6 benchmark với các kích thước khác nhau:

| Tên | Cells | Nets | Pins | Sử dụng |
|-----|-------|------|------|---------|
| small_01 | 20 | 30 | 124 | Testing, Debug |
| small_02 | 50 | 75 | 309 | Testing |
| medium_01 | 100 | 150 | 576 | Training |
| medium_02 | 200 | 300 | 1213 | Training |
| large_01 | 500 | 750 | 3015 | Evaluation |
| large_02 | 1000 | 1500 | 6036 | Evaluation |

**Tạo thêm benchmark:**
```bash
python generate_benchmarks.py --name custom --cells 300 --nets 450
```

### 2. OpenROAD Designs (Verilog)

Các design thực tế từ OpenROAD project:

| Design | Mô tả |
|--------|-------|
| gcd | Greatest Common Divisor - đơn giản |
| aes | AES Encryption - trung bình |
| jpeg | JPEG Encoder - phức tạp |
| ibex | RISC-V CPU Core |
| ariane | RISC-V 64-bit Core |

---

## Sử dụng

### 1. Web Interface (Khuyến nghị)

```bash
streamlit run app.py
```

Mở trình duyệt: `http://localhost:8501`

**Tính năng:**
- Demo Graph Coloring
- Demo RL Placement  
- Training với visualization
- Load custom benchmark

### 2. Command Line

#### Parse benchmark:
```python
from src.graph_parser import BookshelfParser

parser = BookshelfParser('./benchmarks/medium_01')
circuit = parser.parse()
print(f"Cells: {circuit.num_cells()}, Nets: {circuit.num_nets()}")
```

#### Graph Coloring:
```python
from src.graph_coloring import GraphColoring, ColoringAlgorithm

coloring = GraphColoring(circuit.graph)
result = coloring.color(ColoringAlgorithm.DSATUR)
print(f"Colors needed: {result.num_colors}")
```

#### RL Environment:
```python
from src.rl_environment import VLSIPlacementEnv

env = VLSIPlacementEnv(circuit, grid_size=10)
obs, info = env.reset()
action = env.action_space.sample()
obs, reward, done, truncated, info = env.step(action)
```

---

## Training

### Quick Demo (100 episodes)
```bash
python train.py
```

### Full Training
```bash
python train.py train --episodes 1000 --agent dqn --save-dir ./results
```

### Training với benchmark cụ thể
```bash
python train.py train \
  --benchmark ./benchmarks/medium_01 \
  --episodes 500 \
  --agent dqn \
  --lr 0.0001 \
  --gamma 0.99
```

### Tham số training

| Tham số | Giá trị mặc định | Mô tả |
|---------|------------------|-------|
| --episodes | 1000 | Số episodes training |
| --agent | dqn | Agent: dqn hoặc ppo |
| --lr | 0.0001 | Learning rate |
| --gamma | 0.99 | Discount factor |
| --grid-size | 10 | Kích thước grid placement |
| --save-dir | ./results | Thư mục lưu kết quả |

### Evaluation
```bash
python train.py eval --model-path ./results/best_model.pt
```

---

## API Reference

### GraphColoring

```python
from src.graph_coloring import GraphColoring, ColoringAlgorithm

# Khởi tạo
coloring = GraphColoring(graph)

# Các thuật toán
ColoringAlgorithm.GREEDY       # Greedy đơn giản
ColoringAlgorithm.DSATUR       # DSatur (khuyến nghị)
ColoringAlgorithm.WELSH_POWELL # Welsh-Powell
ColoringAlgorithm.BACKTRACKING # Backtracking

# Chạy coloring
result = coloring.color(ColoringAlgorithm.DSATUR)
# result.coloring: Dict[node, color]
# result.num_colors: int
# result.valid: bool
```

### DQNAgent

```python
from src.dqn_agent import DQNAgent

agent = DQNAgent(
    state_dim=100,
    action_dim=100,
    learning_rate=1e-4,
    gamma=0.99,
    dueling=True  # Dueling DQN architecture
)

# Chọn action
action = agent.select_action(state, training=True)

# Lưu experience
agent.store_experience(state, action, reward, next_state, done)

# Train
loss = agent.train()

# Save/Load
agent.save('./models/model.pt')
agent.load('./models/model.pt')
```

### VLSIPlacementEnv

```python
from src.rl_environment import VLSIPlacementEnv

env = VLSIPlacementEnv(circuit, grid_size=10)

# Gym interface
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action)

# Info dict chứa:
# - current_cell: cell đang được đặt
# - placed_count: số cell đã đặt
# - wirelength: tổng HPWL (khi kết thúc)
```

---

## Kết quả mong đợi

| Metric | Mục tiêu |
|--------|----------|
| Wirelength | Giảm 10-20% so với random |
| Training time | < 30 phút cho medium benchmark |
| Graph Coloring | 100% valid, tối thiểu số màu |

---

## Troubleshooting

### Lỗi import torch
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Lỗi Streamlit
```bash
pip install streamlit --upgrade
```

### Benchmark không load được
- Kiểm tra file .aux trong thư mục benchmark
- Đảm bảo có đủ 4 file: .nodes, .nets, .pl, .scl

---

## Liên hệ

- **GitHub**: [OpenROAD Project](https://github.com/The-OpenROAD-Project)
- **ISPD Contests**: [ispd.cc](http://www.ispd.cc)

---

*VLSI AI Research Project - 2024*
