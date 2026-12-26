import numpy as np

FARTHEST = 60


def save(path, points, colours, cameras, K, pictures, **per_point):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, points=np.concatenate(points).astype(np.float32), colours=np.concatenate(colours).astype(np.uint8), counts=[len(one) for one in points], cameras=cameras, K=K, pictures=pictures, **{k: np.concatenate(v).astype(np.float32) for k, v in per_point.items()})


# every pixel put at its depth, seen from the first camera
def save_depth(path, depth, cameras, K, pictures):
    height, width = depth.shape[1:]
    row, column = np.mgrid[:height, :width] + 0.5
    rays = np.stack([(column - K[0, 2]) / K[0, 0], (row - K[1, 2]) / K[1, 1], np.ones((height, width))], -1)
    near = np.isfinite(depth) & (depth > 0) & (depth < FARTHEST)
    points = [(rays * far[..., None])[good] @ camera[:3, :3].T + camera[:3, 3] for far, good, camera in zip(depth, near, cameras)]
    save(path, points, [picture[good] for picture, good in zip(pictures, near)], cameras, K, pictures)
