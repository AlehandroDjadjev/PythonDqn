"""Watch the best saved DQN play Breakout without training."""

import math
import time
from pathlib import Path

import cv2
import torch

from atarienv import create_env
from convnet import ConvNet


CHECKPOINT = Path(__file__).resolve().parent / "output" / "weights" / "onlinenetbest.pt"
WINDOW = "Breakout - DQN"
FPS = 15  # 60 Atari frames per second / 4 frames per action.


def load_model(action_count, device, checkpoint=CHECKPOINT):
    model = ConvNet(actions=action_count).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.eval()


@torch.inference_mode()
def choose_action(model, state, device):
    observation = torch.as_tensor(state, dtype=torch.float32, device=device)
    observation = observation.unsqueeze(0) / 255.0
    return model(observation).argmax().item()


def show_frame(env, frame_start):
    frame = cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR)
    frame = cv2.resize(frame, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    cv2.imshow(WINDOW, frame)
    delay = max(1, math.ceil((1 / FPS - (time.perf_counter() - frame_start)) * 1000))
    if cv2.waitKey(delay) & 0xFF in (27, ord("q")):
        return False
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False  # The window was closed.


def main(checkpoint=CHECKPOINT, device=None):
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use --device cpu or a CUDA-enabled PyTorch installation.")
    env = create_env(render_mode="rgb_array")
    window_created = False
    try:
        model = load_model(env.action_space.n, device, checkpoint)
        print(f"Loaded {checkpoint} on {device}. Press Q or Esc to quit.")
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        window_created = True

        episode = 1
        while True:
            state, _ = env.reset()
            score = 0.0
            if not show_frame(env, time.perf_counter()):
                break

            while True:
                frame_start = time.perf_counter()
                action = choose_action(model, state, device)
                state, reward, terminated, truncated, _ = env.step(action)
                score += reward
                if not show_frame(env, frame_start):
                    return
                if terminated or truncated:
                    print(f"Episode {episode} | Score: {score:g}", flush=True)
                    episode += 1
                    break
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
        if window_created:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
