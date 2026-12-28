"""NVIDIA Driver API and NVRTC. No imports here initialize a device.

The kernel and options come from this package. A request cannot supply source,
compiler flags, library paths, device ordinals or process commands.
"""

from __future__ import annotations

import ctypes as c
import ctypes.util
import hashlib
import os
from pathlib import Path

import numpy as np

P, CP, CInt, U, Z, D = c.c_void_p, c.c_char_p, c.c_int, c.c_uint, c.c_size_t, c.c_uint64
ptr, ref = c.POINTER, c.byref


def _function(lib, name, *types):
    f = getattr(lib, name)
    f.argtypes, f.restype = types, CInt
    return f


def _libraries():
    if os.name == "nt":
        driver = c.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        root = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
        roots = (
            [Path(root)]
            if root
            else sorted(
                (Path(os.environ["ProgramFiles"]) / "NVIDIA GPU Computing Toolkit/CUDA").glob("v*"),
                reverse=True,
            )
        )
        for base in roots:
            for folder in (base / "bin", base / "bin/x64"):
                for dll in sorted(folder.glob("nvrtc64_*.dll"), reverse=True):
                    return driver, c.WinDLL(str(dll.resolve()))
        raise RuntimeError("NVRTC not found. Set CUDA_PATH to a CUDA Toolkit 12+ directory.")
    driver = c.CDLL("libcuda.so.1")
    for name in (
        ctypes.util.find_library("nvrtc"),
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
    ):
        if name:
            try:
                return driver, c.CDLL(name)
            except OSError:
                continue
    raise RuntimeError("NVRTC not found. Add your CUDA Toolkit lib64 to the loader search path.")


def _compile(rt, capability):
    err = rt.nvrtcGetErrorString
    err.argtypes, err.restype = [CInt], CP

    def ok(code):
        if code:
            raise RuntimeError(f"NVRTC {code}: {err(code).decode(errors='replace')}")

    major, minor, count = CInt(), CInt(), CInt()
    ok(_function(rt, "nvrtcVersion", ptr(CInt), ptr(CInt))(ref(major), ref(minor)))
    ok(_function(rt, "nvrtcGetNumSupportedArchs", ptr(CInt))(ref(count)))
    archs = (CInt * count.value)()
    ok(_function(rt, "nvrtcGetSupportedArchs", ptr(CInt))(archs))
    compatible = [a for a in archs if a <= capability]
    if not compatible:
        raise RuntimeError("This NVRTC version does not support the selected GPU.")
    target = max(compatible)
    opts = [f"--gpu-architecture=compute_{target}".encode(), b"--std=c++14", b"--fmad=false"]
    program = P()
    source = Path(__file__).with_name("step.cu").read_bytes()
    create = _function(rt, "nvrtcCreateProgram", ptr(P), CP, CP, CInt, P, P)
    ok(create(ref(program), source, b"step.cu", 0, None, None))

    def result(key):
        size = Z()
        ok(_function(rt, "nvrtcGet" + key + "Size", P, ptr(Z))(program, ref(size)))
        buf = c.create_string_buffer(size.value)
        ok(_function(rt, "nvrtcGet" + key, P, P)(program, buf))
        return buf.value

    try:
        status = _function(rt, "nvrtcCompileProgram", P, CInt, ptr(CP))(
            program, len(opts), (CP * len(opts))(*opts)
        )
        if status:
            raise RuntimeError(
                "Kernel compilation failed: " + result("ProgramLog").decode(errors="replace")
            )
        ptx = result("PTX")
        return ptx, {
            "nvrtc": f"{major.value}.{minor.value}",
            "ptx_target": target,
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "ptx_sha256": hashlib.sha256(ptx).hexdigest(),
        }
    finally:
        ok(_function(rt, "nvrtcDestroyProgram", ptr(P))(ref(program)))


class CUDA:
    """A context per leased job. Its buffers stay resident until a snapshot is due."""

    def __init__(self, mesh, u, half):
        self.context = P()
        self.mesh = mesh
        self._state = (u, half)

    def _bind(self, name, *types):
        f = _function(self.driver, name, *types)

        def checked(*args):
            code = f(*args)
            if code:
                desc = CP()
                _function(self.driver, "cuGetErrorString", CInt, ptr(CP))(code, ref(desc))
                message = (desc.value or b"unknown error").decode(errors="replace")
                raise RuntimeError(f"{name}: CUDA {code}, {message}")

        return checked

    def __enter__(self):
        try:
            self._open()
            return self
        except BaseException:
            self.__exit__()
            raise

    def _open(self):
        self.driver, rt = _libraries()
        self._bind("cuInit", U)(0)
        device, major, minor, driver_version = CInt(), CInt(), CInt(), CInt()
        self._bind("cuDeviceGet", ptr(CInt), CInt)(ref(device), 0)
        self._bind("cuDriverGetVersion", ptr(CInt))(ref(driver_version))
        name = c.create_string_buffer(128)
        self._bind("cuDeviceGetName", P, CInt, CInt)(name, len(name), device)
        get_attr = self._bind("cuDeviceGetAttribute", ptr(CInt), CInt, CInt)
        get_attr(ref(major), 75, device)
        get_attr(ref(minor), 76, device)
        capability = major.value * 10 + minor.value
        ptx, info = _compile(rt, capability)
        self.info = {
            **info,
            "backend": "cuda",
            "precision": "float64",
            "device": name.value.decode(errors="replace"),
            "compute": capability,
            "driver": driver_version.value,
        }
        self._close = self._bind("cuCtxDestroy_v2", P)
        self._bind("cuCtxCreate_v2", ptr(P), U, CInt)(ref(self.context), 0, device)
        module, self.func = P(), P()
        self._bind("cuModuleLoadData", ptr(P), CP)(ref(module), ptx)
        self._bind("cuModuleGetFunction", ptr(P), P, CP)(ref(self.func), module, b"leapfrog")
        alloc = self._bind("cuMemAlloc_v2", ptr(D), Z)
        upload = self._bind("cuMemcpyHtoD_v2", D, P, Z)
        self._download = self._bind("cuMemcpyDtoH_v2", P, D, Z)
        self._launch = self._bind("cuLaunchKernel", P, U, U, U, U, U, U, U, P, ptr(P), P)
        self._sync = self._bind("cuCtxSynchronize")

        def put(values, dtype):
            array = np.ascontiguousarray(values, dtype=dtype)
            buf = D()
            alloc(ref(buf), array.nbytes)
            upload(buf, array.ctypes.data, array.nbytes)
            return buf

        m = self.mesh
        n = m.model.nodes
        adj = np.full((8, n), -1, dtype=np.int32)
        for i in range(8):
            adj[i, m.conn[:, i]] = np.arange(len(m.conn), dtype=np.int32)
        u, half = self._state
        self._args = [
            CInt(n * 3),
            c.c_double(m.dt),
            put(adj, np.int32),
            put(m.conn, np.int32),
            put(m.k, np.float64),
            put(m.inv, np.float64),
            put(u, np.float64),
            put(half, np.float64),
            put(u, np.float64),
        ]
        # Alternate displacement input/output. Half velocities are local to a thread.
        self._params = []
        for indices in ((6, 7, 8), (8, 7, 6)):
            addresses = [c.addressof(self._args[j]) for j in (*range(6), *indices)]
            self._params.append((P * len(addresses))(*addresses))
        self._grid, self._flip = (3 * n + 127) // 128, 0

    def advance(self, steps):
        for _ in range(steps):
            self._launch(
                self.func, self._grid, 1, 1, 128, 1, 1, 0, None, self._params[self._flip], None
            )
            self._flip ^= 1

    def snapshot(self):
        self._sync()
        u, v = (np.empty((self.mesh.model.nodes, 3)) for _ in range(2))
        for dest, idx in ((u, 6 + 2 * self._flip), (v, 7)):
            self._download(dest.ctypes.data, self._args[idx], dest.nbytes)
        return u, v

    def __exit__(self, *args):
        if self.context:
            self._close(self.context)
            self.context = P()
