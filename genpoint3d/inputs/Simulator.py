"""Step 1, generate data: plays a world in MuJoCo, a contact's friction and bounce the geometric mean of its two bodies'."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from genpoint3d.inputs.Play import Play
from genpoint3d.inputs.bounce import solref
from genpoint3d.inputs.Unstable import Unstable
from genpoint3d.inputs.World import World

STEP_HZ = 960
STICK = 10
AIR_DENSITY, AIR_VISCOSITY = 1.2, 2e-5
PIECE_MARGIN = 0.001
ARENA_BYTES = 64 << 20
BROKEN = (mj.mjtWarning.mjWARN_BADQPOS, mj.mjtWarning.mjWARN_BADQVEL, mj.mjtWarning.mjWARN_BADQACC, mj.mjtWarning.mjWARN_CNSTRFULL, mj.mjtWarning.mjWARN_CONTACTFULL)
ROLL_AND_SPIN = 6
UNSHARED_FRAME, UNSHARED_TURN = [0.01, 0.02, 0.03], [0.9, 0.1, 0.3, 0.3]


def pair(first, second):
    return np.sqrt(first * second)


class Simulator:
    def __init__(self, world: World):
        spec = mj.MjSpec()
        spec.memory = ARENA_BYTES
        self.substeps = round(STEP_HZ / world.fps)
        spec.option.timestep = 1 / (world.fps * self.substeps)
        spec.option.solver = mj.mjtSolver.mjSOL_NEWTON
        spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone, spec.option.impratio = mj.mjtCone.mjCONE_ELLIPTIC, STICK
        spec.option.density, spec.option.viscosity = AIR_DENSITY, AIR_VISCOSITY
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], condim=ROLL_AND_SPIN)
        for i, piece in enumerate(world.still_pieces):
            spec.add_mesh(name=f"still{i}", uservert=np.asarray(piece, np.float64).flatten())
            spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=f"still{i}", margin=PIECE_MARGIN, condim=ROLL_AND_SPIN)
        for i, body in enumerate(world.bodies):
            frame = spec.worldbody.add_body(name=f"body{i}", pos=[0, 0, 0])
            frame.add_freejoint()
            frame.explicitinertial = 1
            frame.mass, frame.inertia, frame.ipos, frame.iquat = 1.0, [1.0, 2.0, 3.0], UNSHARED_FRAME, UNSHARED_TURN
            for j, piece in enumerate(body.pieces):
                spec.add_mesh(name=f"body{i}_{j}", uservert=np.asarray(piece, np.float64).flatten(), maxhullvert=world.hull_points)
                frame.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=f"body{i}_{j}", margin=PIECE_MARGIN, condim=ROLL_AND_SPIN)
        self.model = spec.compile()
        self.data = mj.MjData(self.model)
        if not np.array_equal(self.model.jnt_bodyid, np.arange(1, len(world.bodies) + 1)):
            raise ValueError("the bodies were not compiled in order")
        self.geom_owner = self.model.geom_bodyid.copy()

    def play(self, world: World, frames):
        return self.play_motion(world, frames).poses

    def play_motion(self, world: World, frames):
        m, d = self.model, self.data
        if len(world.bodies) != m.nbody - 1:
            raise ValueError(f"{len(world.bodies)} bodies played in a world built for {m.nbody - 1}")
        m.opt.gravity[:] = world.gravity
        for i, body in enumerate(world.bodies, 1):
            moments, axes = np.linalg.eigh(body.inertia_about_centre)
            if np.linalg.det(axes) < 0:
                axes[:, 0] *= -1
            m.body_mass[i] = body.mass
            m.body_inertia[i] = moments
            m.body_ipos[i] = body.centre_of_mass
            m.body_iquat[i] = np.roll(Rotation.from_matrix(axes).as_quat(), 1)
        mj.mj_setConst(m, d)
        mj.mj_resetData(m, d)
        for i, body in enumerate(world.bodies):
            q, v = m.jnt_qposadr[i], m.jnt_dofadr[i]
            rotation, origin = body.pose[:3, :3], body.pose[:3, 3]
            d.qpos[q:q + 3] = origin
            d.qpos[q + 3:q + 7] = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
            arm = rotation @ body.centre_of_mass
            d.qvel[v:v + 3] = body.centre_speed - np.cross(body.spin, arm)
            d.qvel[v + 3:v + 6] = rotation.T @ body.spin
            d.qacc_warmstart[v:v + 3] = body.acceleration - np.cross(body.spin_acceleration, arm) - np.cross(body.spin, np.cross(body.spin, arm))
            d.qacc_warmstart[v + 3:v + 6] = rotation.T @ body.spin_acceleration
        friction = np.array([world.floor_friction, *(b.friction for b in world.bodies)])
        bounce = np.array([world.floor_bounce, *(b.bounce for b in world.bodies)])
        rolling = np.array([world.floor_rolling, *(b.rolling for b in world.bodies)])
        spinning = np.array([world.floor_spinning, *(b.spinning for b in world.bodies)])
        bodies = len(world.bodies)
        poses = np.zeros((frames, bodies, 4, 4))
        poses[..., 3, 3] = 1
        centre_speeds, spins, accelerations, spin_accelerations = (np.zeros((frames, bodies, 3)) for _ in range(4))
        touching = np.zeros((frames, bodies), bool)
        centre_of_mass = np.array([b.centre_of_mass for b in world.bodies])
        for f in range(frames):
            mj.mj_kinematics(m, d)
            rotation = d.xmat[1:].reshape(-1, 3, 3)
            poses[f, :, :3, :3] = rotation
            poses[f, :, :3, 3] = d.xpos[1:]
            arm = (rotation @ centre_of_mass[..., None])[..., 0]
            velocity, acceleration = d.qvel.reshape(-1, 6), d.qacc_warmstart.reshape(-1, 6)
            spins[f] = (rotation @ velocity[:, 3:, None])[..., 0]
            centre_speeds[f] = velocity[:, :3] + np.cross(spins[f], arm)
            spin_accelerations[f] = (rotation @ acceleration[:, 3:, None])[..., 0]
            accelerations[f] = acceleration[:, :3] + np.cross(spin_accelerations[f], arm) + np.cross(spins[f], np.cross(spins[f], arm))
            if f + 1 < frames:
                for _ in range(self.substeps):
                    touching[f] |= self._step(friction, bounce, rolling, spinning)
        broken = [w.name for w in BROKEN if d.warning[w].number]
        if broken:
            raise Unstable(f"MuJoCo warned {broken}: the play is not physics")
        return Play(poses, centre_speeds, spins, accelerations, spin_accelerations, touching)

    def _step(self, friction, bounce, rolling, spinning):
        m, d = self.model, self.data
        mj.mj_step1(m, d)
        n = d.ncon
        touched = np.zeros(m.nbody, bool)
        if n:
            first, second = self.geom_owner[d.contact.geom1[:n]], self.geom_owner[d.contact.geom2[:n]]
            touched[first] = touched[second] = True
            d.contact.friction[:n, :2] = pair(friction[first], friction[second])[:, None]
            d.contact.friction[:n, 2] = pair(spinning[first], spinning[second])
            d.contact.friction[:n, 3:] = pair(rolling[first], rolling[second])[:, None]
            d.contact.solref[:n] = solref(pair(bounce[first], bounce[second]))
            mj.mj_makeConstraint(m, d)
            mj.mj_island(m, d)
            mj.mj_projectConstraint(m, d)
            mj.mj_fwdVelocity(m, d)
        mj.mj_step2(m, d)
        return touched[1:]
