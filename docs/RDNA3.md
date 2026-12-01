# RDNA 3 (Radeon RX 7000 series): status of the port

WrongGPU runs on RDNA 4 (RX 9000 series, gfx1200 / gfx1201). This page tracks the work to run it on RDNA 3 as well
(RX 7900 XTX / XT / GRE, RX 7800 XT, RX 7700 XT, RX 7600 XT / 7600; gfx1100, gfx1101, gfx1102). RDNA 4 support stays
as it is: the RDNA 3 path is a second target next to it, not a replacement.

**RDNA 3 is not supported yet.** The launcher and the runtime still hand an RX 7000 board to AMD FSR; the log line now
names it as an RDNA 3 board.

## Why it is more than a new device id

Every network in WrongGPU is built on instructions that RDNA 4 has and RDNA 3 does not:

| RDNA 4 feature the kernels use | On RDNA 3 | What the port does |
|---|---|---|
| FP8 (E4M3) matrix multiply, `v_wmma_f32_16x16x16_fp8_fp8` | no FP8 matrix instruction | widen the FP8 operands to FP16 (exact: every E4M3 value is an FP16 value) and use the FP16 matrix multiply |
| gfx12 WMMA register layouts (8 K values per lane, accumulator row `v + 8h`) | gfx11 layouts (all 16 K values per lane, both wave halves identical, accumulator row `2v + h`) | the two wave halves swap K values and accumulator rows (`v_permlanex16`) around every matrix multiply |
| hardware FP8 conversions (`v_cvt_pk_fp8_f32`, `v_cvt_f32_fp8`, `v_cvt_pk_f32_fp8`) | none | the existing software conversions (`WG_SOFT_FP8`), bit-identical by design |
| FP8 dot product `v_dot4_f32_fp8_fp8` (option `WG_NORM_DOT4`) | none | software form |
| `v_pk_max_num_f16` / `v_pk_min_num_f16` (Model K clamp) | other instruction names | the compiler builtins (`WGK_ASM_CLAMP=0`) |
| split workgroup barrier (`s_barrier_signal` / `s_barrier_wait`, Model K I/O) | none | one ordinary barrier |
| gfx12 wait counters in the profiling helpers (`s_wait_loadcnt` ...) | `s_waitcnt` | gfx11 forms |
| AMD driver intrinsic channel for D3D12 matrix ops (`clean/dx12/hlsl/wg_ags.hlsli`), FP8 format `0x7` and FP8 conversions | unknown whether the driver offers any of it on RDNA 3; FP8 certainly not | **not started** (see below) |

There is no RDNA 3 equivalent of the FP8 matrix instruction itself. The FP16 replacement does the same work with
bigger operands, so even a finished port will run each matrix multiply at a lower rate than on RDNA 4, plus the cost of
the lane exchanges. RX 7000 performance numbers do not exist yet.

## What is done

- `clean/kernels/wg_platform.h`, "RDNA 3 bridge": building for gfx1100 / gfx1101 / gfx1102 (or a host build with
  `-DWG_GFX11=1`) gives the kernels gfx12's `wg_wmma_fp8`, `wg_wmma_f16` and `wg_wmma_f16acc` on top of gfx11's FP16
  matrix instructions, and switches to the software FP8 conversions. The kernel sources themselves are unchanged.
- Model M (`clean/kernels`) and Model K (`clean/k/kernels`) compile for gfx1100, gfx1101 and gfx1102, with no FP8
  instruction left in the code objects.
- `clean/runner/build.py` accepts `WG_GPU_ARCH=gfx1100` (and gfx1101 / gfx1102, also as `--extra-archs`) as
  experimental targets.
- The host emulator has gfx11's FP16 matrix instruction in its own layouts, and stops a run whose two wave halves hold
  different operands. `clean/tests/test_gfx11_bridge_emu.py` runs Model M's stages and all of Model K's stages (FP32 and
  FP16 accumulation) through the bridge and requires the same bytes as the gfx12 build.
- `clean/runtime/rdna4.h`: `rdna3_device_id` (Navi 31 `744C`, Navi 32 `747E`, Navi 33 `7480`) names RX 7000 boards in
  the refusal line. They are still refused.

## What the emulator cannot show

The emulator sums every matrix multiply exactly. Real hardware does not have to: whether gfx11's FP16 WMMA adds the 16
exact products with the same rounding as gfx12's FP8 WMMA is a hardware question. If it differs, the output differs
slightly from RDNA 4's (as it does between the HIP and D3D12 paths where the driver regroups), and the whole-frame
tolerances of the spec decide whether that is acceptable. The WMMA probes (`clean/runtime/tests/test_wmma_probe.cpp`,
`clean/kernels/probe.hip`) are the place to measure it on an RX 7000 card.

## Next steps

1. **Measure on an RX 7000 card** (HIP): build with `WG_GPU_ARCH=gfx1100`, run the WMMA probes and the stage tests
   against an RDNA 4 build, and record the differences.
2. **D3D12 port** (the path games use, `clean/dx12`): the same bridge in `wg_platform.hlsli` with `WaveReadLaneAt` or
   the driver's lane operations, built as a second kernel set per target. First find out whether the AMD driver's
   intrinsic channel offers the FP16 matrix multiply on RDNA 3 at all; if it does not, the D3D12 kernels need a
   non-matrix fallback, which would be much slower.
3. **Performance**: the bridge spends two to four lane exchanges per operand and four per accumulator on every matrix
   multiply. Kernels that chain multiplies into one accumulator can keep it in the gfx11 layout between them, and the
   weight packing (`clean/runner/packing.py`, `D_ROW` "gfx11") can absorb the accumulator layout directly.
4. **Accept RDNA 3 boards** in `clean/runtime/rdna4.h`, the launcher (`clean/installer/src/wg_core/checks.cpp`) and the
   Ray Reconstruction runtime, only after 1 and 2 pass. Ray Reconstruction (`clean/rr_f`) has only D3D12 kernels, so
   it waits for step 2; frame generation's HIP kernels (`clean/fg`, groundwork) call gfx12 builtins directly and are
   not covered by the bridge.
