"""Device-resident normal impact. Reuse the unchanged CUDA plate stepper."""

from __future__ import annotations

import ctypes as c
from hashlib import sha256
from pathlib import Path

import numpy as np

from .cuda import CUDA, CInt, CP, D, P, Z, _function, _libraries, ptr, ref


def _contact_ptx(rt, target):
    """Build only the contact kick for the same NVRTC target as step.cu."""
    source = Path(__file__).with_name("impact.cu").read_bytes()
    opts = [f"--gpu-architecture=compute_{target}".encode(), b"--std=c++14", b"--fmad=false"]
    program = P()

    def check(code):
        if code:
            raise RuntimeError(f"impact.cu: NVRTC error {code}")

    def result(key):
        size = Z()
        check(_function(rt, "nvrtcGet" + key + "Size", P, ptr(Z))(program, ref(size)))
        buf = c.create_string_buffer(size.value)
        check(_function(rt, "nvrtcGet" + key, P, P)(program, buf))
        return buf.value

    create = _function(rt, "nvrtcCreateProgram", ptr(P), CP, CP, CInt, P, P)
    check(create(ref(program), source, b"impact.cu", 0, None, None))
    try:
        compile_program = _function(rt, "nvrtcCompileProgram", P, CInt, ptr(CP))
        if compile_program(program, len(opts), (CP * len(opts))(*opts)):
            raise RuntimeError("impact.cu: " + result("ProgramLog").decode(errors="replace"))
        ptx = result("PTX")
        return ptx, {
            "contact_source_sha256": sha256(source).hexdigest(),
            "contact_ptx_sha256": sha256(ptx).hexdigest(),
        }
    finally:
        check(_function(rt, "nvrtcDestroyProgram", ptr(P))(ref(program)))


class ImpactCUDA(CUDA):
    """In each step the ball and plate receive equal and opposite contact impulses."""

    def __init__(self, mesh, u, half, z, vz):
        super().__init__(mesh, u, half)
        self._ball = (z, vz)

    def _open(self):
        m = self.mesh
        if any(np.shape(a) != (m.model.nodes, 3) for a in self._state):
            raise ValueError("expected displacement and half velocity at each node")
        if np.shape(self._ball) != (2,):
            raise ValueError("expected scalar ball displacement and half velocity")
        nodes = np.asarray(m.contact_nodes)
        if (
            nodes.ndim != 1 or not 1 <= len(nodes) <= 4 or nodes.dtype.kind not in "iu"
            or np.any(nodes < 0) or np.any(nodes >= m.model.nodes)
            or np.shape(m.weights) != nodes.shape
        ):
            raise ValueError("invalid contact stencil")

        super()._open()
        _, rt = _libraries()
        ptx, info = _contact_ptx(rt, self.info["ptx_target"])
        self.info.update(info)
        module, self._kick = P(), P()
        self._bind("cuModuleLoadData", ptr(P), CP)(ref(module), ptx)
        get = self._bind("cuModuleGetFunction", ptr(P), P, CP)
        get(ref(self._kick), module, b"hertz_kick")
        alloc = self._bind("cuMemAlloc_v2", ptr(D), Z)
        upload = self._bind("cuMemcpyHtoD_v2", D, P, Z)

        def put(values, dtype):
            array = np.ascontiguousarray(values, dtype=dtype)
            buf = D()
            alloc(ref(buf), array.nbytes)
            upload(buf, array.ctypes.data, array.nbytes)
            return buf

        self._contact = (
            put((*self._ball, 0.0), np.float64), CInt(len(nodes)), put(nodes, np.int32),
            put(m.weights, np.float64), c.c_double(m.hertz), c.c_double(m.ball_mass),
            c.c_double(m.overlap_guard),
        )
        self._kick_params = []
        # Borrow dt, inverse masses, current displacement and half velocity
        # from CUDA._open. Both displacement buffers must be handled.
        for current in (6, 8):
            plate = [self._args[j] for j in (1, 5, current, 7)]
            addresses = [c.addressof(a) for a in (*plate, *self._contact)]
            self._kick_params.append((P * len(addresses))(*addresses))

    def advance(self, steps):
        for _ in range(steps):
            # Same stream orders the kick before the internal force and plate drift.
            params = self._kick_params[self._flip]
            self._launch(self._kick, 1, 1, 1, 1, 1, 1, 0, None, params, None)
            super().advance(1)

    def snapshot(self):
        u, half = super().snapshot()
        ball = np.empty(3)
        self._download(ball.ctypes.data, self._contact[0], ball.nbytes)
        if ball[2]:
            raise ValueError("compression exceeded the time-step estimate")
        return u, half, float(ball[0]), float(ball[1])
