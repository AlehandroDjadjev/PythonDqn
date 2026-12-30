"""Write RGB Atari frames to a video without requiring MoviePy."""

from pathlib import Path

import cv2


class EvaluationVideo:
    def __init__(self, path, fps=15):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.writer = None

    def add(self, rgb_frame):
        if rgb_frame is None:
            raise RuntimeError("The evaluation environment did not return an RGB frame.")
        height, width = rgb_frame.shape[:2]
        if self.writer is None:
            self.writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps, (width, height),
            )
            if not self.writer.isOpened():
                self.writer.release()
                self.writer = None
                raise RuntimeError(f"Could not open video writer for {self.path}")
        self.writer.write(cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR))

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
