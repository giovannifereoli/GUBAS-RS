"""Use a GUBAS binary asteroid inside Scarabaeus (SCB) orbit determination.

SCB propagates a spacecraft in km, km/s and TDB seconds past J2000, and takes
extra forces as ``scb.CustomDynamicModel`` objects.  This module supplies two
pieces built on a ``gubas_rs.DynamicsModel``:

``BinaryEphemeris``
    Propagates the binary once (Rust DOP853) on a regular grid and serves the
    positions, velocities and attitudes of both bodies at any epoch by cubic
    Hermite interpolation (the GUBAS equations give the node derivatives, so
    a 30 s grid keeps the interpolation error near 1e-9 km for Didymos).
    ``write_spk`` stores the two trajectories as a SPICE SPK (type 13), so
    SCB's SPICE-based measurement models see the same bodies.

``BinaryGravity``
    The gravity of both bodies on a spacecraft: each body's own series (the
    inertia integrals to the model's order, monopole included) evaluated in its
    body frame at the attitude of the ephemeris, with the exact position
    gradient.  ``to_scb()`` wraps it into ``scb.CustomDynamicModel``.

Example
-------
.. code-block:: python

    import gubas
    import scarabaeus as scb
    import spiceypy as sp
    from gubas.scb import BinaryEphemeris, BinaryGravity

    model = gubas.load_model("example/data/hou_config.cfg", work_dir="example/run")
    epoch0 = sp.str2et("2022 SEP 26 23:14:00 TDB")   # epoch of the GUBAS x0
    eph = BinaryEphemeris(model, epoch0, span=(epoch0, epoch0 + 2 * 86400.0))
    # GM_ORIGIN: the GM SCB uses for the point mass of the propagation origin
    gravity = BinaryGravity(eph, origin="barycenter", central_gm=GM_ORIGIN)

    force_model = scb.ForceModelTranslation(
        primary_body=spacecraft,
        third_bodies=[sun],
        custom_models=[gravity.to_scb()],
    )

Frames.  GUBAS integrates in its own inertial frame N.  ``rotation`` (3, 3)
maps N components to the components of the SCB propagation frame
(``v_base = rotation @ v_N``); the default identity means N already is that
frame (for example, the GUBAS initial attitude was given in ECLIPJ2000).

Origin.  With ``origin="barycenter"`` the SCB propagation is centred on the
binary's barycentre, which the mutual dynamics leave unaccelerated; with
``origin="primary"`` it is centred on the primary, and the acceleration then
also carries the primary's reflex acceleration (the frame is not inertial).

Point mass of the origin.  SCB always adds the point-mass gravity of the
propagation origin unless a harmonics or polyhedral field replaces it.  The
binary field here already contains both monopoles, so pass the GM SCB uses for
the origin as ``central_gm`` (km^3/s^2): its point-mass term is then subtracted
and the sum is the GUBAS field exactly.
"""

import numpy as np

__all__ = ["BinaryEphemeris", "BinaryGravity"]


def _orthonormalize(m):
    """Nearest rotation matrices (polar factor) of a stack of (..., 3, 3)."""
    u, _, vt = np.linalg.svd(m)
    return u @ vt


class BinaryEphemeris:
    """Trajectory and attitudes of a GUBAS binary at arbitrary SCB epochs.

    Parameters
    ----------
    model : gubas_rs.DynamicsModel
        The binary (``gubas.load_model``).
    epoch0 : float
        Epoch (TDB s past J2000) of the GUBAS initial state ``x0``.
    span : (float, float), optional
        First and last epochs to serve.  Defaults to the config's time span,
        ``(epoch0, epoch0 + tf - t0)``.  It may start before ``epoch0``: the
        binary is then also propagated backward.
    step : float
        Grid step (s) of the propagation and of the interpolation nodes.
    x0 : array (30,), optional
        Initial GUBAS state; defaults to the model's (that of ``ic_input.txt``).
    rotation : array (3, 3), optional
        GUBAS N frame to SCB base frame; default identity.
    rtol, atol : float
        Tolerances of the Rust propagation.
    """

    def __init__(self, model, epoch0, span=None, step=30.0, x0=None, rotation=None,
                 rtol=1e-12, atol=1e-12):
        self.model = model
        self.epoch0 = float(epoch0)
        self.rotation = np.eye(3) if rotation is None else np.asarray(rotation, float)
        if self.rotation.shape != (3, 3):
            raise ValueError("rotation must be a (3, 3) matrix")
        x0 = model.x0 if x0 is None else np.asarray(x0, float)
        if span is None:
            span = (self.epoch0, self.epoch0 + model.tf - model.t0)
        e_lo, e_hi = float(span[0]), float(span[1])
        if not e_lo < e_hi:
            raise ValueError("span must be increasing")
        if not step > 0.0:
            raise ValueError("step must be positive")

        t0 = model.t0
        t_lo, t_hi = t0 + e_lo - self.epoch0, t0 + e_hi - self.epoch0
        pieces_t, pieces_x = [], []
        if t_lo < t0:  # backward from x0, then reversed
            tb = np.append(np.arange(t0, t_lo, -step), t_lo)
            xb = model.propagate(tb, x0=x0, rtol=rtol, atol=atol)
            keep = tb <= t_hi
            pieces_t.append(tb[::-1][keep[::-1]])
            pieces_x.append(xb[::-1][keep[::-1]])
        if t_hi > t0:
            start = max(t0, t_lo)
            tf = np.append(np.arange(t0, t_hi, step), t_hi)
            xf = model.propagate(tf, x0=x0, rtol=rtol, atol=atol)
            keep = tf >= start
            if pieces_t:  # t0 is already the last backward node
                keep[0] = False
            pieces_t.append(tf[keep])
            pieces_x.append(xf[keep])
        self.t = np.concatenate(pieces_t)
        self.x = np.concatenate(pieces_x)
        self.xdot = np.array([model.rhs(xi, ti) for xi, ti in zip(self.x, self.t)])
        self.nu = model.mass_b / (model.mass_a + model.mass_b)
        self.span = (e_lo, e_hi)

    def __deepcopy__(self, memo):
        """Deep copy that shares the ``gubas_rs`` model.

        The compiled model cannot be pickled, and the ephemeris only reads it
        after construction, so copies can share it.  SCB's ``FilterOD`` and
        ``Propagator`` deep-copy the force models they are given.
        """
        import copy

        copied = self.__class__.__new__(self.__class__)
        memo[id(self)] = copied
        memo[id(self.model)] = self.model
        for key, value in self.__dict__.items():
            copied.__dict__[key] = copy.deepcopy(value, memo)
        return copied

    # ── GUBAS time ↔ epoch ─────────────────────────────────────────────────

    def gubas_time(self, epoch):
        """GUBAS time (s) of an SCB epoch."""
        return self.model.t0 + (np.asarray(epoch, float) - self.epoch0)

    # ── interpolation ──────────────────────────────────────────────────────

    def _hermite(self, epoch):
        """Interpolated state and its derivative at one epoch (30,), (30,)."""
        t = float(self.gubas_time(epoch))
        if not (self.t[0] - 1e-9 <= t <= self.t[-1] + 1e-9):
            raise ValueError(
                f"epoch {float(epoch):.6f} is outside the ephemeris span "
                f"[{self.span[0]:.6f}, {self.span[1]:.6f}]")
        k = int(np.clip(np.searchsorted(self.t, t) - 1, 0, len(self.t) - 2))
        h = self.t[k + 1] - self.t[k]
        s = (t - self.t[k]) / h
        x0, x1 = self.x[k], self.x[k + 1]
        d0, d1 = self.xdot[k] * h, self.xdot[k + 1] * h
        h00, h10 = (1 + 2 * s) * (1 - s) ** 2, s * (1 - s) ** 2
        h01, h11 = s * s * (3 - 2 * s), s * s * (s - 1)
        x = h00 * x0 + h10 * d0 + h01 * x1 + h11 * d1
        g00, g10 = 6 * s * (s - 1), (1 - s) * (1 - 3 * s)
        g01, g11 = -g00, s * (3 * s - 2)
        xd = (g00 * x0 + g10 * d0 + g01 * x1 + g11 * d1) / h
        return x, xd

    def state(self, epoch):
        """GUBAS state (30,) at an epoch, with orthonormal attitude matrices."""
        x, _ = self._hermite(epoch)
        x[12:21] = _orthonormalize(x[12:21].reshape(3, 3)).ravel()
        x[21:30] = _orthonormalize(x[21:30].reshape(3, 3)).ravel()
        return x

    def _frame(self, epoch):
        x, xd = self._hermite(epoch)
        cc = _orthonormalize(x[12:21].reshape(3, 3))
        c = _orthonormalize(x[21:30].reshape(3, 3))
        R = self.rotation
        r_n, v_n = cc @ x[0:3], cc @ x[3:6]
        a_n = xd[12:21].reshape(3, 3) @ x[3:6] + cc @ xd[3:6]
        return dict(r=R @ r_n, v=R @ v_n, a=R @ a_n, att_a=R @ cc, att_b=R @ cc @ c)

    def relative(self, epoch):
        """Position (km) and velocity (km/s) of the secondary relative to the
        primary, in the SCB base frame."""
        f = self._frame(epoch)
        return f["r"], f["v"]

    def attitude(self, epoch):
        """Rotation matrices (body frame → SCB base frame) of the primary and
        the secondary."""
        f = self._frame(epoch)
        return f["att_a"], f["att_b"]

    def bodies(self, epoch, origin="barycenter"):
        """Positions and velocities of both bodies relative to ``origin``.

        Returns ``{"primary": (pos, vel), "secondary": (pos, vel)}`` in km and
        km/s, SCB base frame.  ``origin`` is ``"barycenter"`` or ``"primary"``.
        """
        f = self._frame(epoch)
        if origin == "barycenter":
            w_a, w_b = -self.nu, 1.0 - self.nu
        elif origin == "primary":
            w_a, w_b = 0.0, 1.0
        else:
            raise ValueError("origin must be 'barycenter' or 'primary'")
        return {"primary": (w_a * f["r"], w_a * f["v"]),
                "secondary": (w_b * f["r"], w_b * f["v"])}

    # ── SPICE ─────────────────────────────────────────────────────────────

    def write_spk(self, path, primary_id, secondary_id, barycenter_id, frame="J2000",
                  degree=7, comment="GUBAS binary ephemeris"):
        """Write both bodies relative to the barycentre as a type-13 SPK.

        ``frame`` must be the SPICE name of the frame ``rotation`` maps to.  The
        SPK holds only the binary's internal motion: the heliocentric orbit of
        the barycentre comes from the mission kernels.  Needs ``spiceypy``.
        """
        import spiceypy as sp

        epochs = self.epoch0 + (self.t - self.model.t0)
        states = {"primary": [], "secondary": []}
        for e in epochs:
            for name, (p, v) in self.bodies(e, "barycenter").items():
                states[name].append(np.r_[p, v])
        handle = sp.spkopn(str(path), "GUBAS", 0)
        try:
            for name, body in (("primary", primary_id), ("secondary", secondary_id)):
                sp.spkw13(handle, int(body), int(barycenter_id), frame,
                          float(epochs[0]), float(epochs[-1]), comment[:40], int(degree),
                          len(epochs), np.array(states[name]), epochs)
        finally:
            sp.spkcls(handle)


class BinaryGravity:
    """Gravity of a GUBAS binary on a spacecraft, for SCB.

    Parameters
    ----------
    ephemeris : BinaryEphemeris
    origin : {"barycenter", "primary"}
        Centre of the SCB propagation (see the module notes).
    central_gm : float, optional
        GM (km^3/s^2) of the point mass SCB adds for the propagation origin;
        its term is subtracted so the total is the binary field alone.
    """

    def __init__(self, ephemeris, origin="barycenter", central_gm=None):
        if origin not in ("barycenter", "primary"):
            raise ValueError("origin must be 'barycenter' or 'primary'")
        self.ephemeris = ephemeris
        self.model = ephemeris.model
        self.origin = origin
        self.central_gm = central_gm
        self._key = None
        self._val = None

    def _evaluate(self, position, epoch):
        p = np.asarray(position, float).reshape(3)
        key = (float(epoch), p.tobytes())
        if key == self._key:
            return self._val
        eph = self.ephemeris
        f = eph._frame(epoch)
        nu = eph.nu if self.origin == "barycenter" else 0.0
        acc, grad = np.zeros(3), np.zeros((3, 3))
        for body, centre, att in ((0, -nu * f["r"], f["att_a"]),
                                  (1, (1.0 - nu) * f["r"], f["att_b"])):
            a_b, g_b = self.model.field_acceleration(att.T @ (p - centre), body)
            acc += att @ a_b
            grad += att @ g_b @ att.T
        if self.origin == "primary":
            # reflex acceleration of the primary, which carries the frame
            acc -= -eph.nu * f["a"]
        if self.central_gm is not None:
            rn = np.linalg.norm(p)
            acc += self.central_gm * p / rn**3
            grad += self.central_gm * (np.eye(3) / rn**3 - 3.0 * np.outer(p, p) / rn**5)
        self._key, self._val = key, (acc, grad)
        return acc, grad

    def acceleration(self, position, epoch):
        """Acceleration (km/s^2) at ``position`` (km, SCB base frame, relative
        to the origin) and ``epoch`` (TDB s past J2000)."""
        return self._evaluate(position, epoch)[0].copy()

    def partial_by_position(self, position, epoch):
        """Exact gradient ∂a/∂r (1/s^2), (3, 3)."""
        return self._evaluate(position, epoch)[1].copy()

    def to_scb(self, name="GUBASBinaryGravity"):
        """This field as an ``scb.CustomDynamicModel`` (needs ``scarabaeus``)."""
        try:
            import scarabaeus as scb
        except ImportError as exc:  # pragma: no cover - depends on the user's setup
            raise ImportError("scarabaeus is not installed: "
                              "pip install git+https://github.com/CCAR-ORCCA/scarabaeus") from exc
        if not hasattr(scb, "CustomDynamicModel"):  # pragma: no cover
            raise ImportError("this scarabaeus has no CustomDynamicModel; update it")
        return scb.CustomDynamicModel(
            name, self.acceleration,
            partial_by_position=self.partial_by_position,
            depends_on_position=True, depends_on_velocity=False,
        )
