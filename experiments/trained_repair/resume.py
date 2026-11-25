# Pause / resume state for long training runs, so one run can span several short GPU jobs.

# Front Matter
import hashlib
import os
import random
import time

import numpy as np
import torch

PAUSE_RC = 75            # exit code of a run that saved its state and stopped at the deadline
SAVE_MARGIN_S = 6 * 60   # stop training this long before the job ends, to save the state
STATE_FILE = "train_state.pt"
STAGE2_FILE = "stage2.pt"


def seconds_left():
    """
    Seconds until the job ends, from the SQ_END_EPOCH variable set by the pool job.

    Outputs:
        - left (float | None): Seconds left, or None when no deadline is set
    """
    end = os.environ.get("SQ_END_EPOCH")
    return None if not end else float(end) - time.time()


def blocks_digest(blocks):
    """
    Short digest of the training token blocks, to check a resumed run sees the same data.

    Inputs:
        - blocks (Tensor): Token blocks

    Outputs:
        - digest (str): Hex digest
    """
    return hashlib.sha256(blocks.cpu().numpy().tobytes()).hexdigest()[:16]


def capture_rng():
    """
    Snapshot of every random generator the training loop can draw from.

    Outputs:
        - rng (dict): Python, NumPy, torch CPU and CUDA states
    """
    return {"py": random.getstate(), "np": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(rng):
    """
    Put the generators back to a snapshot from capture_rng.

    Inputs:
        - rng (dict): Snapshot
    """
    random.setstate(rng["py"])
    np.random.set_state(rng["np"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])


def optim_checksum(optim):
    """
    Sum of the optimizer state tensors, to detect a state that did not load back.

    Inputs:
        - optim (Optimizer): Optimizer

    Outputs:
        - total (float): Sum over floating-point and integer state tensors
    """
    total = 0.0
    for st in optim.state.values():
        for v in st.values():
            if torch.is_tensor(v):
                total += float(v.detach().double().sum().cpu())
    return total


def save_state(path, state):
    """
    Write a state dict atomically (temp file, then rename).

    Inputs:
        - path (str | Path): Target file
        - state (dict): Anything torch.save accepts
    """
    path = str(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok = True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_state(path):
    """
    Read a state dict written by save_state.

    Inputs:
        - path (str | Path): File

    Outputs:
        - state (dict | None): State, or None when the file does not exist
    """
    path = str(path)
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location = "cpu", weights_only = False)
