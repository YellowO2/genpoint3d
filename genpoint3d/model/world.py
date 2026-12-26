# box: our scene in the physics engine: the ground, and one free body for each thing that could move
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

GRAVITY = 10.0
STEP = 1 / 480
FRICTION = [0.5, 0.005, 0.0001]
DENSITY = 300
CORNERS = 200
LOOKED_BACK = 8
INSIDE = 0.01


def corners(points):
    points = points[ConvexHull(points).vertices]
    return points[np.random.default_rng(0).permutation(len(points))[:CORNERS]]


# speed and spin of a path of poses at its last moment, from its last few frames: falling or carried, whichever fits them better
def speeds(path, fps, up):
    last = path[-LOOKED_BACK:]
    times = (np.arange(len(last)) - len(last) + 1) / fps
    fits = [np.polyfit(times, last[:, :3, 3] + 0.5 * pull * times[:, None] ** 2 * up, 1, full=True)[:2] for pull in (0, GRAVITY)]
    speed = min(fits, key=lambda fit: fit[1].sum())[0][0]
    turns = Rotation.from_matrix(last[:, :3, :3] @ last[-1, :3, :3].T).as_rotvec()
    return speed, times @ turns / (times @ times)


def as_quat(turn):
    return Rotation.from_matrix(turn).as_quat()[[3, 0, 1, 2]]


def built(bodies, up, floor, apart):
    spec = mujoco.MjSpec()
    spec.option.timestep, spec.option.gravity = STEP, (-GRAVITY * up).tolist()
    turn = Rotation.align_vectors(up[None], [[0, 0, 1]])[0].as_matrix()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1000, 1000, 1], pos=(up * floor).tolist(), quat=as_quat(turn).tolist(), friction=FRICTION)
    for i, (pieces, path) in enumerate(bodies):
        body = spec.worldbody.add_body(name=f"body{i}", pos=path[-1, :3, 3].tolist(), quat=as_quat(path[-1, :3, :3]).tolist())
        body.add_freejoint()
        for k, piece in enumerate(pieces):
            spec.add_mesh(name=f"piece{i}_{k}", uservert=piece.ravel().tolist())
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"piece{i}_{k}", density=DENSITY, friction=FRICTION)
    for one, other in apart:
        spec.add_exclude(bodyname1=f"body{one}", bodyname2=f"body{other}")
    return spec.compile()


# two bodies that already stand in each other do not push each other: that is our error, not a hit
def inside_each_other(bodies, up, floor):
    model = built(bodies, up, floor, [])
    state = mujoco.MjData(model)
    mujoco.mj_forward(model, state)
    deep = state.contact.geom[state.contact.dist < -INSIDE]
    pairs = np.sort(model.geom_bodyid[deep], axis=1) - 1
    return np.unique(pairs[pairs[:, 0] >= 0], axis=0).tolist()


# our places are a little off, and a thing that starts in the ground would be thrown out of it
def lifted(pieces, path, up, floor):
    under = floor - (np.concatenate(pieces) @ path[-1, :3, :3].T + path[-1, :3, 3]).dot(up).min()
    out = path.copy()
    out[:, :3, 3] += max(under, 0) * up
    return pieces, out


# each body: its pieces around its own middle, its path of poses so far; played on for some frames from the last one
def played(bodies, up, floor, fps, frames):
    bodies = [lifted(pieces, path, up, floor) for pieces, path in bodies]
    model = built(bodies, up, floor, inside_each_other(bodies, up, floor))
    state, made = mujoco.MjData(model), []
    for i, (_, path) in enumerate(bodies):
        at = model.jnt_dofadr[model.body(f"body{i}").jntadr[0]]
        speed, spin = speeds(path, fps, up)
        state.qvel[at:at + 3], state.qvel[at + 3:at + 6] = speed, path[-1, :3, :3].T @ spin
    ids = [model.body(f"body{i}").id for i in range(len(bodies))]
    for _ in range(frames):
        mujoco.mj_step(model, state, round(1 / fps / STEP))
        poses = np.tile(np.eye(4), (len(bodies), 1, 1))
        poses[:, :3, :3], poses[:, :3, 3] = state.xmat[ids].reshape(-1, 3, 3), state.xpos[ids]
        made.append(poses)
    return np.stack(made, 1), model
