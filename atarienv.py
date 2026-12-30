import gymnasium as gym
import ale_py

from gymnasium.wrappers import(AtariPreprocessing, FrameStackObservation)
from gymnasium.vector import AsyncVectorEnv, AutoresetMode

gym.register_envs(ale_py)

def create_env(render=False, render_mode=None):
    if render_mode is None and render:
        render_mode = "human"
    env = gym.make("ALE/Breakout-v5", frameskip=1, render_mode=render_mode)
    env = AtariPreprocessing(env,frame_skip=4,screen_size=84,grayscale_obs=True,scale_obs=False)
    env = FrameStackObservation(env,stack_size=4)
    return env


class ServeInfo(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.fire_action = self.env.unwrapped.get_action_meanings().index("FIRE")

    def step(self, action):
        missed_serve = False
        if action != self.fire_action:
            ram = self.env.unwrapped.ale.getRAM()
            missed_serve = bool(ram[101] == 0 and ram[94] == 0)
        state, reward, terminated, truncated, info = self.env.step(action)
        info["missed_serve"] = missed_serve
        return state, reward, terminated, truncated, info


def create_training_env():
    return ServeInfo(create_env(render=False))


class ParallelEnvironments:
    def __init__(self, count):
        self.env = AsyncVectorEnv(
            [create_training_env] * count,
            shared_memory=True,
            context="spawn",
            autoreset_mode=AutoresetMode.DISABLED,
        )
        self.state, _ = self.env.reset()
        self.actions = self.env.single_action_space.n
        self.fire_action = self.env.get_attr("fire_action")[0]

    def step(self, actions):
        next_states, rewards, terminated, truncated, info = self.env.step(actions)
        ended = terminated | truncated
        self.state = next_states
        if ended.any():
            # Keep terminal observations for replay; reset only ended games.
            self.state, _ = self.env.reset(options={"reset_mask": ended})
        return next_states, rewards, terminated, truncated, info["missed_serve"]

    def close(self):
        self.env.close()
