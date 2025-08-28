import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from env import SimulatedOsuEnv 
import torch
import numpy as np

def make_env():
    weights = [0.8, 0.2, 0.0]  # Difficulty can be adjusted here
    env = SimulatedOsuEnv(weights=weights, dt=0.02, max_visible_objects=10)
    return env
env = DummyVecEnv([make_env])

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=2.5e-4,
    n_steps=1024,
    batch_size=64,
    n_epochs=4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    verbose=1,
    tensorboard_log="./ppo_logs/",
    device="cuda",
)


# Train the agent for a specified number of timesteps
timesteps = 100000 
model.learn(total_timesteps=timesteps)

# Save the trained model
model.save("model")