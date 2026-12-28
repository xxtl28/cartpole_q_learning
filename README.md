# CartPole Q-Learning Agent

**Author:** Andrea Li  
**Date:** November 7, 2026

## Overview

This project implements a Q-learning reinforcement learning agent to solve the `CartPole-v1` environment using Gymnasium.

The goal is to balance a pole attached to a moving cart by training an agent to learn which actions maximize its cumulative reward.

## Methodology

| Parameter | Value |
|---|---|
| Algorithm | Q-learning |
| Environment | CartPole-v1 |
| State representation | Discretized continuous state space |
| Learning rate (α) | 0.1 |
| Discount factor (γ) | 0.99 |
| Initial exploration rate (ε) | 1.0 |
| Training episodes | 10,000 |

## State Discretization

The continuous state space is divided into discrete bins to make tabular Q-learning possible.

The four state variables are:

- Cart position
- Cart velocity
- Pole angle
- Pole angular velocity

## Results

The trained Q-learning agent achieved an average reward of **500 across 100 test episodes**, reaching the maximum episode length in every run.

### Training Progress

![Training Rewards](results/training_rewards.png)

### Testing Performance

![Testing Performance](results/performance.png)

## Technologies

- Python
- NumPy
- Gymnasium
- Matplotlib

## Acknowledgments & AI Assistance

Claude (Anthropic) was used as a learning tool and development aid throughout this project. It helped explain reinforcement learning concepts and Q-learning implementation.

I reviewed and revised the code based on my growing understanding of the underlying concepts. This project served as an opportunity to develop my understanding of reward-based learning, state discretization, and exploration vs. exploitation.

## How to Run

**1. Clone the repository**

```bash
git clone https://github.com/xxtl28/cartpole_q_learning.git
cd cartpole_q_learning
```

**2. Install dependencies**

```bash
python3 -m pip install -r requirements.txt
```

**3. Run the project**

```bash
python3 cartpole.py
```
