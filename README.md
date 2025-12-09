# VLSI AI Research Project

Nghiên cứu và ứng dụng Trí tuệ Nhân tạo trong Sắp đặt/Định tuyến Vi mạch  
sử dụng **Thuật toán Tô màu Đồ thị** và **Học Tăng cường Sâu (Deep RL)**

## 🎯 Mục tiêu

- Áp dụng Graph Coloring cho layer assignment và track assignment
- Sử dụng Deep RL (DQN/PPO) cho cell placement optimization
- Tích hợp Graph Neural Network để encode circuit topology

## 📁 Cấu trúc Project

```
Doann/
├── src/
│   ├── graph_parser.py     # Parse ISPD/Bookshelf benchmarks
│   ├── graph_coloring.py   # Graph coloring algorithms
│   ├── gnn_encoder.py      # Graph Neural Network encoder
│   ├── rl_environment.py   # Gymnasium environments
│   ├── dqn_agent.py        # DQN & PPO agents
│   └── visualizer.py       # Visualization utilities
├── benchmarks/             # ISPD benchmark files
├── models/                 # Saved trained models
├── results/                # Training results
├── app.py                  # Streamlit web interface
├── train.py                # Training script
└── requirements.txt
```

## 🚀 Cài đặt

```bash
# Tạo virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# Cài đặt dependencies
pip install -r requirements.txt
```

## 💻 Sử dụng

### 1. Web Interface (Streamlit)
```bash
streamlit run app.py
```

### 2. Training
```bash
# Quick demo
python train.py

# Full training
python train.py train --episodes 1000 --agent dqn --save-dir ./results

# With benchmark
python train.py train --benchmark ./benchmarks/sample --episodes 500
```

### 3. Evaluation
```bash
python train.py eval --model-path ./results/best_model.pt
```

## 📊 Thuật toán

### Graph Coloring
- **Greedy**: O(V + E), đơn giản
- **DSatur**: O(V² log V), ưu tiên saturation
- **Welsh-Powell**: O(V log V + E), sắp xếp theo degree

### Deep RL
- **DQN**: Double DQN + Dueling Architecture
- **PPO**: Clipped objective + GAE

## 📚 References

1. Google. "A Graph Placement Methodology for Fast Chip Design." Nature, 2021.
2. Mirhoseini et al. "Chip Placement with Deep Reinforcement Learning."
3. ISPD Benchmarks: http://www.ispd.cc/

## 👤 Author

VLSI AI Research Project - 2024
