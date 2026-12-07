"""Nominal rigid-body dynamics of a serial arm, NumPy. Read from a URDF (load_urdf) or a MuJoCo model (load_mjcf; here the UR5e, 6 revolute joints).

    M(q) qdd + c(q, qd) + g(q) = tau

URDF -> Chain: the joints from the base to `tip_link`, each with its fixed origin transform and axis. Every
link that is not on the chain (the gripper jaw, the frame links) is welded to its parent at q = 0 and its
mass folded in, so the gripper counts as one rigid body.

Forward kinematics gives for each moving body k: rotation R_k, COM position p_k, and for each joint j its
world axis z_j and origin o_j. With L[k, j] = 1 for j <= k (joint j moves body k):
    Jw_k[:, j] = z_j                           Jv_k[:, j] = z_j x (p_k - o_j)
    M = diag(armature) + sum_k m_k Jv_k^T Jv_k + Jw_k^T (R_k I_k R_k^T) Jw_k
Velocity-product (Coriolis/centrifugal) and gravity terms, from Newton-Euler projected through the Jacobians:
    w_k = sum_{j<=k} z_j qd_j            zdot_j = w_{parent of j} x z_j
    alpha_k = sum_{j<=k} zdot_j qd_j     (angular acceleration of body k at qdd = 0)
    a_k = sum_{j<=k} qd_j [zdot_j x (p_k - o_j) + z_j x (pdot_k - odot_j)]   (COM acceleration at qdd = 0)
    c + g = sum_k Jv_k^T m_k (a_k - g_vec) + Jw_k^T (Iw_k alpha_k + w_k x Iw_k w_k)
tests/test_dynamics.py checks M and c + g against MuJoCo's own (mj_fullM, qfrc_bias) on the UR5e model.
All functions take batched q, qd of shape (..., n).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np


def rpy_matrix(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _vec(s: str | None, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    return np.array([float(v) for v in s.split()]) if s else np.array(default, float)


@dataclass
class Chain:
    names: list            # joint names
    T_origin: np.ndarray   # (n, 4, 4) parent link frame -> joint frame (at q = 0)
    mass: np.ndarray       # (n,)  lumped mass of each moving body
    com: np.ndarray        # (n, 3) COM in the body's own frame
    inertia: np.ndarray    # (n, 3, 3) inertia about the COM, in the body's own frame
    armature: np.ndarray   # (n,) rotor inertia through the gearbox
    lower: np.ndarray
    upper: np.ndarray
    g: float = 9.81

    @property
    def n(self) -> int:
        return len(self.names)

    def __post_init__(self) -> None:
        n = self.n
        self.L = np.tril(np.ones((n, n)))          # L[k, j] = 1 if joint j moves body k
        self.Ls = np.tril(np.ones((n, n)), -1)     # strictly before
        self.gvec = np.array([0.0, 0.0, -self.g])


def load_urdf(path: str, tip_link: str, armature) -> Chain:
    root = ET.parse(path).getroot()
    links = {l.get("name"): l for l in root.findall("link")}
    joints = root.findall("joint")
    child_of = {j.find("child").get("link"): j for j in joints}

    def T_of(el) -> np.ndarray:
        o = el.find("origin")
        T = np.eye(4)
        if o is not None:
            T[:3, :3] = rpy_matrix(_vec(o.get("rpy")))
            T[:3, 3] = _vec(o.get("xyz"))
        return T

    def inertial(name):
        """(mass, com, inertia about com) of one link, in the link frame."""
        i = links[name].find("inertial")
        if i is None:
            return 0.0, np.zeros(3), np.zeros((3, 3))
        T = T_of(i)
        a = {k: float(v) for k, v in i.find("inertia").attrib.items()}
        I = np.array([[a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]], [a["ixz"], a["iyz"], a["izz"]]])
        return float(i.find("mass").get("value")), T[:3, 3], T[:3, :3] @ I @ T[:3, :3].T

    # the chain: walk up from the tip
    chain, link = [], tip_link
    while link in child_of:
        j = child_of[link]
        if j.get("type") != "fixed":
            chain.append(j)
        link = j.find("parent").get("link")
    chain = chain[::-1]
    on_chain = {j.find("child").get("link") for j in chain}
    for j in chain:
        assert j.get("type") == "revolute" and np.allclose(_vec(j.find("axis").get("xyz")), [0, 0, 1]), "z-axis revolute only"

    def subtree(link, T):
        """Mass properties of `link` and everything welded below it (off-chain), in the frame of T's origin."""
        m, c, I = inertial(link)
        bodies = [(m, T[:3, :3] @ c + T[:3, 3], T[:3, :3] @ I @ T[:3, :3].T)]
        for j in joints:
            ch = j.find("child").get("link")
            if j.find("parent").get("link") == link and ch not in on_chain:
                bodies += subtree(ch, T @ T_of(j))        # welded at q = 0 (the gripper jaw: closed)
        return bodies

    mass, com, inertia = [], [], []
    for j in chain:
        bodies = subtree(j.find("child").get("link"), np.eye(4))
        mt = sum(b[0] for b in bodies)
        ct = sum(b[0] * b[1] for b in bodies) / mt
        It = sum(b[2] + b[0] * ((b[1] - ct) @ (b[1] - ct) * np.eye(3) - np.outer(b[1] - ct, b[1] - ct)) for b in bodies)
        mass.append(mt), com.append(ct), inertia.append(It)
    lim = [j.find("limit") for j in chain]
    return Chain([j.get("name") for j in chain], np.stack([T_of(j) for j in chain]), np.array(mass), np.stack(com),
                 np.stack(inertia), np.broadcast_to(np.asarray(armature, float), (len(chain),)).copy(),
                 np.array([float(l.get("lower")) for l in lim]), np.array([float(l.get("upper")) for l in lim]))


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a x b over the last axis (broadcasting); faster than np.cross for many small vectors."""
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], -1)


def kinematics(ch: Chain, q: np.ndarray):
    """R (..., n, 3, 3) body rotations, p (..., n, 3) COMs, z / o (..., n, 3) joint axes / origins, in the base frame."""
    sh = q.shape[:-1]
    R_prev, t_prev = np.broadcast_to(np.eye(3), sh + (3, 3)), np.zeros(sh + (3,))
    R, p, z, o = [], [], [], []
    for k in range(ch.n):
        Rj = R_prev @ ch.T_origin[k, :3, :3]                   # joint frame
        oj = t_prev + R_prev @ ch.T_origin[k, :3, 3]
        c, s = np.cos(q[..., k]), np.sin(q[..., k])
        Rz = np.zeros(sh + (3, 3))
        Rz[..., 0, 0], Rz[..., 0, 1], Rz[..., 1, 0], Rz[..., 1, 1], Rz[..., 2, 2] = c, -s, s, c, 1.0
        Rk = Rj @ Rz
        R.append(Rk), z.append(Rj[..., :, 2]), o.append(oj), p.append(oj + Rk @ ch.com[k])
        R_prev, t_prev = Rk, oj
    return np.stack(R, -3), np.stack(p, -2), np.stack(z, -2), np.stack(o, -2)


def mass_and_bias(ch: Chain, q: np.ndarray, qd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """M (..., n, n) and c + g (..., n)."""
    R, p, z, o = kinematics(ch, q)
    L = ch.L[..., None]
    zj = z[..., None, :, :]                                    # (..., 1, j, 3)
    Jv = cross(zj, p[..., :, None, :] - o[..., None, :, :]) * L   # (..., k, j, 3)
    Jw = np.broadcast_to(zj, Jv.shape) * L
    Iw = R @ ch.inertia @ R.swapaxes(-1, -2)                    # (..., k, 3, 3)
    JvT = Jv.swapaxes(-1, -2)                                   # (..., k, 3, j)
    JwT = Jw.swapaxes(-1, -2)
    M = ((ch.mass[:, None, None] * (Jv @ JvT)).sum(-3)              # sum_k m_k Jv_k^T Jv_k
         + (Jw @ Iw @ JwT).sum(-3) + np.diag(ch.armature))
    w = np.cumsum(z * qd[..., None], -2)                        # (..., k, 3) body angular velocities
    w_par = np.concatenate([np.zeros_like(w[..., :1, :]), w[..., :-1, :]], -2)
    zdot = cross(w_par, z)
    alpha = np.cumsum(zdot * qd[..., None], -2)
    pdot = (JvT @ qd[..., None, :, None])[..., 0]               # (..., k, 3)
    odot = ((cross(zj, o[..., :, None, :] - o[..., None, :, :]) * ch.Ls[..., None]) * qd[..., None, :, None]).sum(-2)
    a = ((cross(zdot[..., None, :, :], p[..., :, None, :] - o[..., None, :, :])
          + cross(zj, pdot[..., :, None, :] - odot[..., None, :, :])) * (L * qd[..., None, :, None])).sum(-2)
    F = ch.mass[:, None] * (a - ch.gvec)
    Iww = (Iw @ w[..., None])[..., 0]
    N = (Iw @ alpha[..., None])[..., 0] + cross(w, Iww)
    bias = (JvT.swapaxes(-1, -2) @ F[..., None])[..., 0].sum(-2) + (Jw @ N[..., None])[..., 0].sum(-2)
    return M, bias


def forward_dynamics(ch: Chain, q: np.ndarray, qd: np.ndarray, tau: np.ndarray) -> np.ndarray:
    M, b = mass_and_bias(ch, q, qd)
    return np.linalg.solve(M, (tau - b)[..., None])[..., 0]


def _z_to(axis: np.ndarray) -> np.ndarray:
    """A rotation whose z column is the unit vector `axis`."""
    z = axis / np.linalg.norm(axis)
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(a, z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def load_mjcf(path: str, joints: list, armature=None, payload: dict | None = None) -> Chain:
    """Chain from a MuJoCo model (here the UR5e from MuJoCo Menagerie, which ships no URDF), read at q = 0.

    Each chain frame k sits at joint k's anchor with its z along the joint axis (so the same kinematics as a URDF
    chain). Every body that is not a chain joint's own body (none on the UR5e) must be welded below the last one.
    payload: {"body", "mass", "pos"} adds a point mass the nominal model would know about (None: not known)."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)                      # qpos0 = 0 for every hinge here
    jid = [m.joint(j).id for j in joints]
    assert all(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in jid)
    bodies = [int(m.jnt_bodyid[j]) for j in jid]
    C = []                                       # world pose of each chain frame at q = 0
    for j in jid:
        T = np.eye(4)
        T[:3, :3] = _z_to(d.xaxis[j])
        T[:3, 3] = d.xanchor[j]
        C.append(T)
    T_origin, mass, com, inertia = [], [], [], []
    prev = np.eye(4)
    for k, b in enumerate(bodies):
        T_origin.append(np.linalg.inv(prev) @ C[k])
        prev = C[k]
        Rc, oc = C[k][:3, :3], C[k][:3, 3]
        # this body plus every body welded below it that is not itself a chain body
        sub = [b] + [i for i in range(m.nbody) if i not in bodies and _is_below(m, i, b, bodies)]
        parts = []
        for i in sub:
            Ri = d.ximat[i].reshape(3, 3)
            parts.append((m.body_mass[i], Rc.T @ (d.xipos[i] - oc), Rc.T @ Ri @ np.diag(m.body_inertia[i]) @ Ri.T @ Rc))
        mt = sum(p[0] for p in parts)
        ct = sum(p[0] * p[1] for p in parts) / mt
        It = sum(p[2] + p[0] * ((p[1] - ct) @ (p[1] - ct) * np.eye(3) - np.outer(p[1] - ct, p[1] - ct)) for p in parts)
        mass.append(mt), com.append(ct), inertia.append(It)
    arm = m.dof_armature[[m.jnt_dofadr[j] for j in jid]] if armature is None else armature
    return Chain(list(joints), np.stack(T_origin), np.array(mass), np.stack(com), np.stack(inertia),
                 np.broadcast_to(np.asarray(arm, float), (len(jid),)).copy(),
                 m.jnt_range[jid, 0].copy(), m.jnt_range[jid, 1].copy())


def _is_below(m, i: int, b: int, chain_bodies: list) -> bool:
    """True if body i hangs from body b with no chain body in between."""
    while i > 0:
        i = int(m.body_parentid[i])
        if i == b:
            return True
        if i in chain_bodies:
            return False
    return False
