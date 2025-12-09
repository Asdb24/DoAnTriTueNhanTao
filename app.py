"""
VLSI AI Research - Streamlit Web Application
Interactive demo for placement/routing with RL and Graph Coloring
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import os
import time

# Page config
st.set_page_config(
    page_title="VLSI AI Research",
    page_icon="🔌",
    layout="wide"
)

# Import project modules
from src.graph_parser import create_sample_circuit, BookshelfParser, CircuitGraph
from src.graph_coloring import GraphColoring, ColoringAlgorithm, LayerAssignment, TrackAssignment
from src.rl_environment import VLSIPlacementEnv
from src.dqn_agent import DQNAgent
from src.visualizer import PlacementVisualizer, GraphVisualizer, LAYER_COLORS


def main():
    st.title("🔌 VLSI AI Research Platform")
    st.markdown("""
    **Nghiên cứu và ứng dụng AI trong sắp đặt/định tuyến vi mạch**
    
    Sử dụng thuật toán tô màu đồ thị và học tăng cường sâu (Deep RL).
    """)
    
    # Sidebar
    st.sidebar.title("⚙️ Cài đặt")
    
    mode = st.sidebar.radio(
        "Chọn chế độ:",
        ["📊 Demo Graph Coloring", "🎮 Demo RL Placement", "📈 Training", "📁 Load Benchmark"]
    )
    
    if mode == "📊 Demo Graph Coloring":
        demo_graph_coloring()
    elif mode == "🎮 Demo RL Placement":
        demo_rl_placement()
    elif mode == "📈 Training":
        training_page()
    else:
        load_benchmark_page()


def demo_graph_coloring():
    """Graph coloring demo page."""
    st.header("🎨 Graph Coloring Demo")
    
    st.markdown("""
    So sánh các thuật toán tô màu đồ thị:
    - **Greedy**: Đơn giản, nhanh
    - **DSatur**: Ưu tiên đỉnh bão hòa cao
    - **Welsh-Powell**: Sắp xếp theo bậc
    """)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        graph_type = st.selectbox(
            "Loại đồ thị:",
            ["Petersen", "Random Geometric", "Complete Bipartite", "Cycle", "Circuit Graph"]
        )
        
        if graph_type == "Random Geometric":
            n_nodes = st.slider("Số đỉnh:", 10, 50, 20)
            radius = st.slider("Bán kính:", 0.1, 0.5, 0.3)
            G = nx.random_geometric_graph(n_nodes, radius)
        elif graph_type == "Complete Bipartite":
            n1 = st.slider("Nhóm 1:", 3, 10, 5)
            n2 = st.slider("Nhóm 2:", 3, 10, 5)
            G = nx.complete_bipartite_graph(n1, n2)
        elif graph_type == "Cycle":
            n = st.slider("Số đỉnh:", 5, 30, 10)
            G = nx.cycle_graph(n)
        elif graph_type == "Circuit Graph":
            circuit = create_sample_circuit()
            G = circuit.graph
        else:
            G = nx.petersen_graph()
        
        algorithm = st.selectbox(
            "Thuật toán:",
            ["DSatur", "Greedy", "Welsh-Powell", "So sánh tất cả"]
        )
    
    with col2:
        coloring = GraphColoring(G)
        
        if algorithm == "So sánh tất cả":
            # Compare all algorithms
            results = {}
            for algo in [ColoringAlgorithm.GREEDY, ColoringAlgorithm.DSATUR, ColoringAlgorithm.WELSH_POWELL]:
                result = coloring.color(algo)
                results[algo.value] = result
            
            # Display comparison
            st.subheader("Kết quả so sánh")
            
            comp_data = []
            for name, result in results.items():
                comp_data.append({
                    "Thuật toán": name.upper(),
                    "Số màu": result.num_colors,
                    "Hợp lệ": "✅" if result.valid else "❌"
                })
            st.table(comp_data)
            
            # Plot
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            pos = nx.spring_layout(G, seed=42)
            
            for ax, (name, result) in zip(axes, results.items()):
                colors = [LAYER_COLORS[result.coloring.get(n, 0) % len(LAYER_COLORS)] 
                         for n in G.nodes()]
                nx.draw(G, pos, ax=ax, node_color=colors, with_labels=True, 
                       node_size=400, font_size=8)
                ax.set_title(f"{name.upper()}\n({result.num_colors} màu)")
            
            st.pyplot(fig)
            
        else:
            algo_map = {
                "Greedy": ColoringAlgorithm.GREEDY,
                "DSatur": ColoringAlgorithm.DSATUR,
                "Welsh-Powell": ColoringAlgorithm.WELSH_POWELL
            }
            
            result = coloring.color(algo_map[algorithm])
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Số màu sử dụng", result.num_colors)
            with col_b:
                st.metric("Trạng thái", "✅ Hợp lệ" if result.valid else "❌ Có xung đột")
            
            # Plot
            fig, ax = plt.subplots(figsize=(8, 6))
            pos = nx.spring_layout(G, seed=42)
            colors = [LAYER_COLORS[result.coloring.get(n, 0) % len(LAYER_COLORS)] 
                     for n in G.nodes()]
            nx.draw(G, pos, ax=ax, node_color=colors, with_labels=True,
                   node_size=500, font_size=10, font_weight='bold')
            ax.set_title(f"Graph Coloring - {algorithm}")
            st.pyplot(fig)
            
            # Color classes
            with st.expander("Chi tiết nhóm màu"):
                classes = coloring.get_color_classes()
                for color, nodes in sorted(classes.items()):
                    st.markdown(f"**Màu {color}**: {', '.join(str(n) for n in nodes)}")


def demo_rl_placement():
    """RL Placement demo page."""
    st.header("🎮 RL Placement Demo")
    
    st.markdown("""
    Demo đặt cell sử dụng:
    - **Random Policy**: Đặt ngẫu nhiên
    - **Trained Agent**: Agent DQN đã huấn luyện
    """)
    
    circuit = create_sample_circuit()
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        grid_size = st.slider("Grid size:", 5, 20, 10)
        policy = st.radio("Policy:", ["Random", "Greedy Heuristic"])
        
        if st.button("🚀 Chạy Placement"):
            env = VLSIPlacementEnv(circuit, grid_size=grid_size)
            obs, info = env.reset()
            
            positions = {}
            total_reward = 0
            
            progress = st.progress(0)
            status = st.empty()
            
            step = 0
            done = False
            
            while not done:
                if policy == "Random":
                    action = env.action_space.sample()
                else:
                    # Simple greedy: minimize distance to connected cells
                    action = greedy_action(env, obs)
                
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                total_reward += reward
                
                # Store position
                if env.state and env.state.current_cell:
                    pass  # Position stored in env
                
                step += 1
                progress.progress(min(step / circuit.num_cells(), 1.0))
                status.text(f"Bước {step}: Reward = {reward:.2f}")
                time.sleep(0.1)
            
            # Get final positions
            positions = env.state.cell_positions.copy()
            
            st.success(f"Hoàn thành! Total Reward: {total_reward:.2f}")
            st.metric("Wirelength", f"{info.get('wirelength', 0):.1f}")
            
            # Store in session
            st.session_state['positions'] = positions
            st.session_state['circuit'] = circuit
    
    with col2:
        if 'positions' in st.session_state:
            positions = st.session_state['positions']
            circuit = st.session_state['circuit']
            
            viz = PlacementVisualizer(circuit)
            fig = viz.plot_placement(positions, title="Kết quả Placement")
            st.pyplot(fig)
        else:
            st.info("Nhấn 'Chạy Placement' để xem kết quả")


def greedy_action(env, obs):
    """Simple greedy action selection."""
    # For now, just return center of grid
    return env.action_space.n // 2


def training_page():
    """Training configuration page."""
    st.header("📈 Huấn luyện Agent")
    
    st.markdown("""
    Cấu hình và chạy huấn luyện RL agent.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Cấu hình")
        
        agent_type = st.selectbox("Agent:", ["DQN", "PPO"])
        episodes = st.number_input("Số episodes:", 100, 10000, 500)
        grid_size = st.slider("Grid size:", 5, 20, 10)
        lr = st.select_slider("Learning rate:", 
                              options=[1e-5, 1e-4, 1e-3], 
                              value=1e-4,
                              format_func=lambda x: f"{x:.0e}")
        gamma = st.slider("Gamma (discount):", 0.9, 0.999, 0.99)
    
    with col2:
        st.subheader("Hyperparameters")
        
        if agent_type == "DQN":
            epsilon_start = st.slider("Epsilon start:", 0.5, 1.0, 1.0)
            epsilon_end = st.slider("Epsilon end:", 0.01, 0.2, 0.05)
            batch_size = st.selectbox("Batch size:", [32, 64, 128], index=1)
            target_update = st.number_input("Target update freq:", 10, 1000, 100)
        else:
            clip_epsilon = st.slider("PPO clip:", 0.1, 0.3, 0.2)
            entropy_coef = st.slider("Entropy coef:", 0.0, 0.1, 0.01)
    
    st.divider()
    
    if st.button("🚀 Bắt đầu huấn luyện", type="primary"):
        st.info("Training sẽ chạy... (Demo - chạy thu gọn)")
        
        # Quick demo training
        circuit = create_sample_circuit()
        env = VLSIPlacementEnv(circuit, grid_size=grid_size)
        
        agent = DQNAgent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
            learning_rate=lr,
            gamma=gamma
        )
        
        rewards = []
        progress = st.progress(0)
        chart = st.empty()
        
        demo_episodes = min(episodes, 50)  # Limit for demo
        
        for ep in range(demo_episodes):
            obs, info = env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                action = agent.select_action(obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                agent.store_experience(obs, action, reward, next_obs, terminated or truncated)
                agent.train()
                obs = next_obs
                episode_reward += reward
                done = terminated or truncated
            
            rewards.append(episode_reward)
            progress.progress((ep + 1) / demo_episodes)
            
            # Update chart
            if ep % 5 == 0:
                fig, ax = plt.subplots(figsize=(8, 3))
                ax.plot(rewards)
                ax.set_xlabel("Episode")
                ax.set_ylabel("Reward")
                ax.set_title("Training Progress")
                chart.pyplot(fig)
                plt.close()
        
        st.success("Training hoàn thành!")
        st.balloons()


def load_benchmark_page():
    """Load benchmark page."""
    st.header("📁 Load Benchmark")
    
    st.markdown("""
    Tải benchmark ISPD/Bookshelf format.
    
    **Hỗ trợ files:**
    - `.nodes` - Cell definitions
    - `.nets` - Net connectivity
    - `.pl` - Initial placement
    - `.scl` - Row/site definitions
    """)
    
    benchmark_path = st.text_input(
        "Đường dẫn benchmark:",
        placeholder="e.g., ./benchmarks/sample/"
    )
    
    if st.button("Load"):
        if benchmark_path and os.path.exists(benchmark_path):
            try:
                parser = BookshelfParser(benchmark_path)
                circuit = parser.parse()
                
                st.success(f"Loaded benchmark successfully!")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Cells", circuit.num_cells())
                col2.metric("Nets", circuit.num_nets())
                col3.metric("Edges", circuit.graph.number_of_edges())
                
                # Show graph
                fig, ax = plt.subplots(figsize=(8, 6))
                pos = nx.spring_layout(circuit.graph, seed=42)
                nx.draw(circuit.graph, pos, ax=ax, node_size=100, alpha=0.7)
                ax.set_title("Circuit Graph")
                st.pyplot(fig)
                
            except Exception as e:
                st.error(f"Lỗi: {str(e)}")
        else:
            st.warning("Đường dẫn không tồn tại. Đang dùng sample circuit...")
            circuit = create_sample_circuit()
            
            col1, col2 = st.columns(2)
            col1.metric("Cells", circuit.num_cells())
            col2.metric("Nets", circuit.num_nets())


if __name__ == "__main__":
    main()
