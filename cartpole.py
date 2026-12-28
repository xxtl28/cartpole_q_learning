# cartpole.py

import gymnasium as gym
import numpy as np
import random
import matplotlib.pyplot as plt

env = gym.make("CartPole-v1")   # creates the game

# settings
# observations
    # index 0: cart position (horizontal)
    # index 1: cart velocity (how fast it moves)
    # index 2: pole angle (tilt of pole)
    # index 3: pole angular velocity (how quickly pole rotates) 
N_BINS = (6, 6, 12, 12)     # discretization
LOWER = [-4.8, -3.0, -0.418, -3.5]
UPPER = [4.8, 3.0, 0.418, 3.5]

ALPHA = 0.1     # learning rate - set to 0.1 b/c not too slow or too fast
GAMMA = 0.99    # discount factor
EPSILON = 1.0   # starting exploration rate - picks random action at beginning
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.999   # how fast epsilon shrinks
EPISODES = 10000    # number of games played in training

# measuring velocity ranges
def measure_v_range(episodes):
    # starts a new game
    observation, info = env.reset()

    # initialize variables
    max_vel = 0
    max_ang_vel = 0

    done = False
    while not done:
        action = env.action_space.sample()  # selects random action (0 or 1)
        # return:
            # new state of game (observation)
            # reward received (reward)
            # whether game ended naturally (terminated)
            # whether limit was reached (truncated)
            # additional information (info)
        observation, reward, terminated, truncated, info = env.step(action)
        max_vel = max(max_vel, abs(observation[1]))     # max cart velocity
            # observation[1] -> accesses cart's velocity
            # abs() gets absolute value
        max_ang_vel = max(max_ang_vel, abs(observation[3])) # pole ang velocity
        done = terminated or truncated

    print("Max cart velocity: " + max_vel)
    print("Max angular velocity: " + max_ang_vel)

# discretization
# to_bin
#   parameters:
#       value - actual observation
#       low - minimum allowed value
#       high - maximum allowed value
#       n_bins - number of bins
#   purpose: 
#       take continuous observation and converts it to bin number
def to_bin(value, low, high, n_bins):
    ratio = (value - low) / (high - low)    # where value sits in range 0 to 1
    bin_index = int(ratio * n_bins)     # scale to bin number
    return max(0, min(n_bins - 1, bin_index))   # clamp to first/last bin
    # min() keeps index from exceeding max
    # max() prevents it from going below 0

# get_state
#   parameters:
#       observation
#   purpose:
#       takes four observations and converts them all to bin numbers
def get_state(observation):
    # one bin per state variable, returned as tuple
    # use tuple b/c need to identify specific combo of 4 bins when accessing
    # Q-Table
    return tuple (  # tuple() collects four resulting bin numbers into one
                    # tuple
        to_bin(observation[i], LOWER[i], UPPER[i], N_BINS[i])
        for i in range(4)   # loops through indices - observation indices
    )

# Q-Table
# one cell per (bin combo, action)
Q = np.zeros(N_BINS + (2,))
# np.zeros() creates array filled entirely w/0s
# N_BINS + (2,) -> adds number 2 to original N_BINS


# choosing actions
# exploration = try random action
# exploitation = choose action w/highest known Q-value

# choose_action():
#   parameters:
#       state - current discretized
#       epsilon - current exploration rate
#   purpose:
#       decides whether AI should explore or exploit
def choose_action(state, epsilon):
    if random.random() < epsilon:   # random.random() generates random decimal
                                    # between 0 and 1
        return env.action_space.sample()    # explore random action
    return int(np.argmax(Q[state]))     # exploit: best known action
    # Q[state] retrieves 2 Q-values for current state
    # np.argmax() finds index of largest value

# updating Q-table
# update_q():
#   parameters:
#       state - previous state
#       action - action AI took
#       reward - reward received
#       next_state - state after taking action
#       terminated - whether episode ended naturally
def update_q(state, action, reward, next_state, terminated):
    if terminated:  # game ended naturally
        target = reward     # no future state to learn from
    else:
        # Q-learning format:
        #   reward - immediate reward received
        #   GAMMA - how much AI values future rewards
        #   Q[next_state] - Q-values for next state
        #   np.max(Q[next_state]) - highest possible Q-value in next state

        # target is equal to immediate reward + discounted best possible future
        # reward
        target = reward + GAMMA * np.max(Q[next_state])

    # update Q-table:
    #   Q[state][action] - finds current Q-value for state & action
    #   target - Q[state][action] - calculates how far curr Q-value is from
    #                               target
    #   then, multiply difference by learning rate (ALPHA)
    #   add this adjustment to old value
    Q[state][action] += ALPHA * (target - Q[state][action])

# training
def train():
    epsilon = EPSILON   # initializes epsilon -> decreases as training goes on
    recent_steps = []   # store how many steps AI survives in each episode
    all_rewards = [] # stores rewards from every episode

    for episode in range(1, EPISODES + 1):  # repeats training process 10000
                                            # times
        observation, info = env.reset() # starts new game -> each game begins
                                        # with fresh environment
        state = get_state(observation)  # converts observation into discretized
                                        # state
        steps = 0   # tracks how many steps AI survives in current episode
        done = False    # game hasn't ended yet

        while not done: # keep playing until game ends
            action = choose_action(state, epsilon)  # AI chooses what to do
            # AI performs action
            observation, reward, terminated, truncated, info = env.step(action)
            # converts new observation into discretized state
            next_state = get_state(observation)

            # AI uses experience to update Q-table
            update_q(state, action, reward, next_state, terminated)

            state = next_state
            steps += 1
            done = terminated or truncated

        # gradually decrease exploration rate
        # make sure rate never falls below 0.01
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)
        recent_steps.append(steps)
        all_rewards.append(steps)

        if episode % 500 == 0:  # calculates average number of steps over last
                                # 500 episodes
            avg = sum(recent_steps) / len(recent_steps)
            print(f"Episode {episode}  avg steps: {avg:.1f}  epsilon: {epsilon:.3f}")
            # clears list so next 500 episodes can be recorded separately
            recent_steps = []

    #visualize training progress
    plt.plot(all_rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("CartPole Q-Learning Training Progress")

    plt.savefig("results/training_rewards.png")
    plt.show()

# testing
# test():
#   parameters:
#       runs = 100 - default number of testing games is 100
#   purpose:
#       see how well the AI performs
def test(runs = 100):
    # store total number of steps across all testing games
    total = 0
    # store results from individual testing game
    test_rewards = []

    for run in range(runs): # repeats testing process 100 times
        # start new game
        observation, info = env.reset()
        done = False
        steps = 0
        while not done:
            state = get_state(observation)  # converts current observation into
                                            # discretized state
            action = int(np.argmax(Q[state]))   # during testing, AI always
                                                # chooses action with highest
                                                # Q-value
            # perform selected action
            observation, reward, terminated, truncated, info = env.step(action)
            steps += 1
            done = terminated or truncated
        total += steps
        test_rewards.append(steps)

    # higher average generally means better performance
    print(f"Average steps over {runs} test games: {total / runs:.1f}")

    # visualize testing performance
    plt.figure()
    plt.plot(range(1, runs + 1), test_rewards)
    plt.xlabel("Test Episode")
    plt.ylabel("Test Reward")
    plt.title("CartPole Testing Performance")

    plt.savefig("results/performance.png")
    plt.show()

# running
if __name__ == "__main__":
    # run training function
    train()
    # run testing function
    test()
    # closes environment
    env.close()