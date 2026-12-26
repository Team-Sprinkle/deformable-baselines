"""Training labels: when each Deform360 gripper holds the object, from the tactile video.

Training may take the contact state from these labels. Vision-only simulation must
not: new motions and other datasets have no tactile recording.

``tactile.mp4`` shows four 16x32 sensors side by side under the camera image, in
a viridis colour map. The video is compressed and the readings are normalised per
episode, so only the presence of pressure is used, never its size in newtons.
"""

from pathlib import Path

import numpy as np

CELL, STRIP_TOP, SENSORS, ROWS = 10, 720, 4, 12  # the URDF pads use 12 of 16 rows
CHANGE = 0.12  # change of a normalised reading that survives video compression
BRIDGE_FRAMES = 15  # half a second; soft objects flicker between zero and one cell


def read_pressed_cells(video: str | Path, start_frame: int) -> np.ndarray:
    """Return (T, 4) counts of cells that differ from their pre-contact reading."""
    import cv2

    palette = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[None], cv2.COLORMAP_VIRIDIS)[0].astype(np.float32)
    capture, frames = cv2.VideoCapture(str(video)), []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if image.shape[:2] != (STRIP_TOP + 16 * CELL, SENSORS * 32 * CELL):
            raise ValueError(f"Unexpected tactile video layout {image.shape} in {video}")
        cells = image[STRIP_TOP + CELL // 2::CELL, CELL // 2::CELL].astype(np.float32)
        frames.append(((cells[:, :, None] - palette) ** 2).sum(-1).argmin(-1) / 255.0)
    capture.release()
    if not frames:
        raise ValueError(f"No frames in {video}")
    values = np.stack(frames).reshape(len(frames), 16, SENSORS, 32)[:, :ROWS]
    # Idle sensors carry stuck cells, so compare with the reading before contact.
    before = np.median(values[:max(5, start_frame - 15)], axis=0)
    return (np.abs(values - before) > CHANGE).sum(axis=(1, 3))


def bridge(active: np.ndarray, frames: int = BRIDGE_FRAMES) -> np.ndarray:
    """Fill interior gaps no longer than ``frames``."""
    out, on = active.copy(), np.flatnonzero(active)
    for a, b in zip(on[:-1], on[1:]):
        if b - a <= frames + 1:
            out[a:b] = True
    return out


def load_holds(source_episode: str | Path, start_frame: int, end_frame: int, grippers: int) -> np.ndarray:
    """Return (T, grippers) booleans for the inclusive frame window."""
    pressed = read_pressed_cells(Path(source_episode) / "tactile.mp4", start_frame)
    pairs = pressed.reshape(len(pressed), 2, 2).sum(-1)[start_frame:end_frame + 1]
    if len(pairs) != end_frame - start_frame + 1:
        raise ValueError(f"Tactile video of {source_episode} ends before frame {end_frame}")
    # One-handed recordings use the second sensor pair; the first is the idle gripper.
    pairs = pairs if grippers == 2 else pairs[:, 1:]
    return np.stack([bridge(pairs[:, g] >= 1) for g in range(grippers)], axis=1)
