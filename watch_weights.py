"""Watch a chosen local or downloaded DQN checkpoint play Breakout."""

import argparse
from pathlib import Path

import watch


def choose_file():
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        directory = watch.CHECKPOINT.parent
        return filedialog.askopenfilename(
            parent=root,
            title="Choose DQN weights",
            initialdir=str(directory if directory.is_dir() else Path.cwd()),
            filetypes=[("PyTorch weights", "*.pt *.pth"), ("All files", "*.*")],
        )
    finally:
        root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path,
                        help="Path to a .pt or .pth weights file (omit to choose a file interactively)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Inference device (default: auto)")
    args = parser.parse_args()

    checkpoint = args.checkpoint
    if checkpoint is None:
        try:
            from tkinter import TclError
        except ImportError as error:
            parser.error(f"Tkinter is unavailable ({error}). Supply the checkpoint path instead.")
        try:
            selected = choose_file()
        except TclError as error:
            # Tk can be installed but unavailable on machines without a display.
            parser.error(f"Could not open the file chooser ({error}). Supply the checkpoint path instead.")
        if not selected:
            return
        checkpoint = Path(selected)

    watch.main(checkpoint, None if args.device == "auto" else args.device)


if __name__ == "__main__":
    main()
