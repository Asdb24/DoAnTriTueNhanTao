"""
Training Script
Train DQN/PPO agent on VLSI placement/routing environment.
"""

import argparse
import os
import json
from datetime import datetime
from tqdm import tqdm
import numpy as np

import torch

from src.graph_parser import BookshelfParser, create_sample_circuit
from src.rl_environment import VLSIPlacementEnv, VLSIRoutingEnv
from src.dqn_agent import DQNAgent, PPOAgent
from src.visualizer import PlacementVisualizer, save_figure


def train_placement(args):
    """Train DQN agent for placement."""
    print("=" * 60)
    print("VLSI Placement Training with Deep RL")
    print("=" * 60)
    
    # Load circuit
    if args.benchmark and os.path.exists(args.benchmark):
        print(f"Loading benchmark: {args.benchmark}")
        parser = BookshelfParser(args.benchmark)
        circuit = parser.parse()
    else:
        print("Using sample circuit")
        circuit = create_sample_circuit()
    
    print(f"Circuit: {circuit.num_cells()} cells, {circuit.num_nets()} nets")
    print(f"Chip size: {circuit.chip_width} x {circuit.chip_height}")
    
    # Create environment
    env = VLSIPlacementEnv(circuit, grid_size=args.grid_size)
    
    print(f"State dim: {env.observation_space.shape[0]}")
    print(f"Action dim: {env.action_space.n}")
    
    # Create agent
    if args.agent == 'dqn':
        agent = DQNAgent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
            hidden_dims=[256, 256, 128],
            learning_rate=args.lr,
            gamma=args.gamma,
            epsilon_start=1.0,
            epsilon_end=0.05,
            epsilon_decay=0.995,
            batch_size=64,
            dueling=True,
            device='auto'
        )
    else:
        agent = PPOAgent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
            hidden_dim=256,
            learning_rate=args.lr,
            gamma=args.gamma,
            device='auto'
        )
    
    print(f"Agent: {args.agent.upper()}, Device: {agent.device}")
    
    # Training loop
    rewards_history = []
    wirelengths = []
    best_reward = float('-inf')
    best_wirelength = float('inf')
    
    print(f"\nTraining for {args.episodes} episodes...")
    print("-" * 60)
    
    pbar = tqdm(range(args.episodes), desc="Training")
    
    for episode in pbar:
        obs, info = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            if args.agent == 'dqn':
                action = agent.select_action(obs, training=True)
            else:
                action, log_prob, value = agent.select_action(obs)
            
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            if args.agent == 'dqn':
                agent.store_experience(obs, action, reward, next_obs, done)
                agent.train()
            else:
                agent.store_transition(obs, action, reward, log_prob, value, done)
            
            obs = next_obs
            episode_reward += reward
        
        # PPO training at episode end
        if args.agent == 'ppo':
            agent.train()
        
        rewards_history.append(episode_reward)
        wirelength = info.get('wirelength', 0)
        wirelengths.append(wirelength)
        
        # Update best
        if episode_reward > best_reward:
            best_reward = episode_reward
            if args.save_dir:
                agent.save(os.path.join(args.save_dir, 'best_model.pt'))
        
        if wirelength > 0 and wirelength < best_wirelength:
            best_wirelength = wirelength
        
        # Update progress bar
        pbar.set_postfix({
            'reward': f'{episode_reward:.1f}',
            'wl': f'{wirelength:.0f}',
            'best_wl': f'{best_wirelength:.0f}',
            'eps': f'{agent.epsilon:.2f}' if hasattr(agent, 'epsilon') else 'N/A'
        })
        
        # Periodic logging
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            avg_wl = np.mean(wirelengths[-100:])
            print(f"\nEpisode {episode+1}: Avg Reward={avg_reward:.2f}, Avg WL={avg_wl:.1f}")
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"Best Reward: {best_reward:.2f}")
    print(f"Best Wirelength: {best_wirelength:.0f}")
    print("=" * 60)
    
    # Save results
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        
        # Save final model
        agent.save(os.path.join(args.save_dir, 'final_model.pt'))
        
        # Save training history
        history = {
            'rewards': rewards_history,
            'wirelengths': wirelengths,
            'best_reward': best_reward,
            'best_wirelength': best_wirelength,
            'args': vars(args)
        }
        with open(os.path.join(args.save_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=2)
        
        # Plot training curves
        viz = PlacementVisualizer(circuit)
        fig = viz.plot_training_progress(
            rewards_history,
            agent.losses if hasattr(agent, 'losses') else [],
            wirelengths,
            title=f"Training Progress ({args.agent.upper()})"
        )
        save_figure(fig, os.path.join(args.save_dir, 'training_progress.png'))
        
        print(f"Results saved to: {args.save_dir}")
    
    return agent, rewards_history, wirelengths


def evaluate(args):
    """Evaluate trained agent."""
    print("Evaluating trained model...")
    
    # Load circuit
    if args.benchmark and os.path.exists(args.benchmark):
        parser = BookshelfParser(args.benchmark)
        circuit = parser.parse()
    else:
        circuit = create_sample_circuit()
    
    # Create environment
    env = VLSIPlacementEnv(circuit, grid_size=args.grid_size)
    
    # Load agent
    agent = DQNAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        device='auto'
    )
    agent.load(args.model_path)
    agent.epsilon = 0  # No exploration
    
    # Run evaluation episodes
    rewards = []
    wirelengths = []
    
    for ep in range(args.eval_episodes):
        obs, info = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(obs, training=False)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated
        
        rewards.append(episode_reward)
        wirelengths.append(info.get('wirelength', 0))
    
    print(f"\nEvaluation Results ({args.eval_episodes} episodes):")
    print(f"  Avg Reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"  Avg Wirelength: {np.mean(wirelengths):.1f} ± {np.std(wirelengths):.1f}")
    print(f"  Best Wirelength: {min(wirelengths):.1f}")


def main():
    parser = argparse.ArgumentParser(description="VLSI AI Training")
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train agent')
    train_parser.add_argument('--benchmark', type=str, default=None,
                              help='Path to benchmark directory')
    train_parser.add_argument('--agent', type=str, default='dqn',
                              choices=['dqn', 'ppo'], help='Agent type')
    train_parser.add_argument('--episodes', type=int, default=1000,
                              help='Number of training episodes')
    train_parser.add_argument('--grid-size', type=int, default=10,
                              help='Placement grid size')
    train_parser.add_argument('--lr', type=float, default=1e-4,
                              help='Learning rate')
    train_parser.add_argument('--gamma', type=float, default=0.99,
                              help='Discount factor')
    train_parser.add_argument('--save-dir', type=str, default='./results',
                              help='Directory to save results')
    
    # Eval command
    eval_parser = subparsers.add_parser('eval', help='Evaluate agent')
    eval_parser.add_argument('--model-path', type=str, required=True,
                             help='Path to trained model')
    eval_parser.add_argument('--benchmark', type=str, default=None,
                             help='Path to benchmark directory')
    eval_parser.add_argument('--grid-size', type=int, default=10,
                             help='Placement grid size')
    eval_parser.add_argument('--eval-episodes', type=int, default=50,
                             help='Number of evaluation episodes')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_placement(args)
    elif args.command == 'eval':
        evaluate(args)
    else:
        # Default: quick training demo
        print("Running quick training demo...")
        demo_args = argparse.Namespace(
            benchmark=None,
            agent='dqn',
            episodes=100,
            grid_size=10,
            lr=1e-4,
            gamma=0.99,
            save_dir='./results/demo'
        )
        train_placement(demo_args)


if __name__ == "__main__":
    main()
