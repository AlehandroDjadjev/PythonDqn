# PythonDqn

PyTorch DQN training for Atari Breakout using eight parallel CPU environments, a CUDA replay buffer, batched inference and gradient updates.

## Train on Vast.ai

Use a CUDA-enabled PyTorch image. From the instance terminal:

```bash
cd /workspace
git clone https://github.com/AlehandroDjadjev/PythonDqn.git
cd PythonDqn
python -m pip install -r requirements-vast.txt
python -c "import torch; print(torch.cuda.is_available())"
python -u train.py
```

For later updates, run `git pull` inside the repository before training. To keep the process training after the terminal closes:

```bash
nohup python -u train.py > training.log 2>&1 &
tail -f training.log
```

## Outputs

- `output/weights/onlinenetbest.pt`: best evaluated network weights.
- `output/weights/onlinenetbest.json`: score metadata for the exact saved best weights.
- `output/weights/onlinenetlast.pt`: network weights saved at normal completion.
- `output/runs/runX/training_graphs.png`: six training graphs.
- `output/runs/runX/logs/`: training and episode metrics, plus evaluation results.
- `output/runs/runX/videos/`: evaluation videos (one game, up to two minutes).

The scripts automatically resume from the best checkpoint if it exists. To resume on a fresh instance, copy the saved best weights and accompanying JSON metadata to the weights directory before starting training. Checkpoints and run outputs are not tracked in Git.

## Watch a checkpoint locally

Use a Python environment with PyTorch and the dependencies in requirements-vast.txt. For desktop playback, use the GUI-enabled OpenCV package (`opencv-python`) instead of `opencv-python-headless`.

```bash
python watch_weights.py path/to/weights.pt
```

Or run `python watch.py` to watch the best checkpoint in the default weights directory.
