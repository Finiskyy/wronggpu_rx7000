# SPDX-License-Identifier: MIT
"""RDNA 3 (gfx11) bridge of clean/kernels/wg_platform.h in the host lane emulator.

The kernels are written for gfx12's WMMA register layouts. A WG_GFX11 build runs them on an emulated gfx11 FP16 WMMA
(its own layouts: all 16 K values per lane, replicated in both wave halves, accumulator rows 2v + h) through the
bridge: FP8 operands widened to FP16, the wave halves exchanging K values and accumulator rows, software FP8
conversions. The emulator stops the run if the two halves ever hold different operands. Both emulated instructions
sum exactly, so any difference between the two builds is a bug of the bridge (layout, widening, exchange).

What this cannot check: whether a real gfx11 FP16 WMMA sums the 16 products with the same bits as a real gfx12 FP8
WMMA. That needs an RX 7000 card (docs/RDNA3.md).
Run: python -m unittest clean.tests.test_gfx11_bridge_emu -v
"""
import os
import subprocess
import tempfile
import unittest

import numpy as np

from clean.reference import swin as S
from clean.runner import build
from clean.tests.test_kernels_emu import build_dir, host_cxx

_BUILD11 = None
_BUILD_K = {}


def build_dir_gfx11():
    global _BUILD11
    if _BUILD11 is None:
        cxx = host_cxx()
        d = tempfile.mkdtemp(prefix="wg_emu11_")
        r = subprocess.run(build.emu_command(cxx, os.path.join(d, "wg_emu.so"), {"WG_GFX11": 1}),
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("gfx11 emulator build failed:\n" + r.stderr)
        _BUILD11 = d
    return _BUILD11


def build_dir_k(gfx11):
    """Model K-only emulator library, gfx12 (False) or the RDNA 3 bridge (True)."""
    if gfx11 not in _BUILD_K:
        from clean.k.runner import k_build
        cxx = host_cxx()
        d = tempfile.mkdtemp(prefix="wg_emu_k11_" if gfx11 else "wg_emu_k_")
        r = subprocess.run(k_build.emu_command(cxx, os.path.join(d, "wg_emu.so"), {"WG_GFX11": 1} if gfx11 else None),
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("model K emulator build failed:\n" + r.stderr)
        _BUILD_K[gfx11] = d
    return _BUILD_K[gfx11]


class TestGfx11BridgeEmu(unittest.TestCase):
    # every Model M stage kind, and maps with several workgroups
    CASES = [("enc1", 8, 12, (2, 2)), ("enc2", 12, 8, (0, 2)), ("b0", 8, 8, (2, 2)), ("b3", 8, 12, (2, 0)),
             ("dec2", 12, 8, (2, 0)), ("dec1", 12, 20, (2, 0)), ("enc1", 36, 32, (2, 2))]

    @classmethod
    def setUpClass(cls):
        from clean.runner.stage_runner import Runner
        cls.r12 = Runner(build_dir(), "", backend="emu")
        cls.r11 = Runner(build_dir_gfx11(), "", backend="emu")

    def test_stages_bit_identical_to_gfx12(self):
        for i, (stage, H, W, offset) in enumerate(self.CASES):
            with self.subTest(stage=stage, H=H, W=W, offset=offset):
                rng = np.random.default_rng(700 + i)
                p = S.random_params(stage, rng)
                x, skip = S.random_inputs(stage, H, W, rng)
                a = self.r12.run(stage, self.r12.pack_weights(stage, p), x, offset, skip)
                b = self.r11.run(stage, self.r11.pack_weights(stage, p), x, offset, skip)
                self.assertEqual(set(a), set(b))
                for k in a:
                    self.assertEqual(np.asarray(a[k]).tobytes(), np.asarray(b[k]).tobytes(), k)


class TestGfx11BridgeModelK(unittest.TestCase):
    """Model K's stages, FP32 accumulation and the FP16-accumulating kernels (@f16, wg_wmma_f16acc)."""

    @classmethod
    def setUpClass(cls):
        from clean.runner.stage_runner import Runner
        cls.r12 = Runner(build_dir_k(False), "", backend="emu", model="K")
        cls.r11 = Runner(build_dir_k(True), "", backend="emu", model="K")

    def test_stages_bit_identical_to_gfx12(self):
        from clean.k.reference import network as N
        from clean.k.reference.f16 import f16
        from clean.k.reference.layout import STAGES, cdiv
        sizes = {0: (21, 13), 1: (11, 7), 2: (9, 8), 3: (8, 9), 4: (8, 8), 5: (8, 8)}
        rng = np.random.default_rng(5)
        P = N.random_network_params(5)
        for st in STAGES:
            name, p, lv = st["name"], P[st["name"]], sizes[st["level"]]
            off = (2 * int(rng.integers(0, 4)), 2 * int(rng.integers(0, 4)))
            if st["kind"] == "dec":
                x = f16(rng.standard_normal((cdiv(lv[1], 2), cdiv(lv[0], 2), st["C_prev"])) * 2)
                kw = {"skip": f16(rng.standard_normal((lv[1], lv[0], st["C"])))}
            else:
                x = f16(rng.standard_normal((lv[1], lv[0], 16 if st.get("embed") else st["C"])) * 2)
                kw = {}
            for suffix in ("", "@f16"):
                with self.subTest(stage=name + suffix):
                    a = self.r12.run(name + suffix, self.r12.pack_weights(name, p), x, off, **kw)
                    b = self.r11.run(name + suffix, self.r11.pack_weights(name, p), x, off, **kw)
                    self.assertEqual(set(a), set(b))
                    for k in a:
                        self.assertEqual(np.asarray(a[k]).tobytes(), np.asarray(b[k]).tobytes(), k)


if __name__ == "__main__":
    unittest.main()
