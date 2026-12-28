===========================================================
CARTPOLE Q-LEARNING AGENT

Author: Andrea Li 
Date: 11.07.2026
===========================================================

OVERVIEW
    This project was made using Q-learning to build a
    reinforcement learning agent to solve the CartPole-v1
    environment using OpenAI Gymnasium

    The goal of the project is to make a moving cart
    balance an attached pole by having it learn which 
    actions maximize its cumulative award.

METHODOLOGY
    Algorithm:              Q-learning
    Environment:            CartPole-v1
    State-representation:   Discretized continuous state
                            space
    Learning rate (α):      0.1
    Discount factor (γ):    0.99
    Initial explore rate (ε): 1.0
    Training episodes:      10,000

STATE DISCRETIZATION
    Continuous state space is divided into bins to make
    tabular Q-learning possible.

    Sate variables include:
        Cart position
        Cart velocity
        Pole angle
        Pole angular velocity

RESULTS
    Trained Q-learning agent reached an average reward of
    500 across 100 test episodes, reaching the max episode
    length every run.

TECHNOLOGIES
    Python
    NumPy
    Gymnasium

ACKNOWLEDGMENTS & AI ASSISTANCE
    Claude (Anthropic) was used as a learning tool and
    development aid throughout this project. It helped
    explain RL concepts and Q-learning implementation.

    I reviewed and revised the code based on my growing
    understanding of underying concepts. This project
    served as an opportunity to develop my understanding
    of reward-based learning, state discretization, and
    exploration vs exploitation.

HOW TO RUN
    pip install -r requirements.txt
    python3 cartpole.py