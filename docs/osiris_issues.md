# OSIRIS problems found while testing

All of these were found in the open-source OSIRIS, osiris-code/osiris commit a858fe1. Other branches were not checked.

1. **`zpulse` with `direction = 2` or `3` gives wrong fields.** `transpose_vdf` in `source/vdf/os-vdf-math.f90` reallocates
   `f2` or `f3`, but leaves `self%buffer` pointing at the memory that was freed. `add()` uses that pointer later.
   `source/osiris-transpose-buffer.patch` fixes it, tested in 2D and 3D.

2. **`zpulse_wall` with `tenv_type = "math"` crashes.** `source/zpulse/os-zpulse-wall.f03` sets up `tenv_math_func`
   (line 397), but evaluates `lon_math_func` (line 738).

3. **`ndfx` and `lehe` are unstable next to open boundaries when dt is close to dx1**, even in vacuum. OSIRIS accepts any
   dt <= dx1 for both. `ndfx` was stable just below the Yee limit and unstable 0.3% above it. `lehe` was stable at
   dt = 0.9 dx1 and unstable in every run between 0.95 and 0.99 dx1. With periodic transverse boundaries both were stable at 0.99 dx1 or more.

4. **2D pulses get the Gouy phase of 3D ones**, (n + 1) atan(z/z0) instead of (n + 1/2) atan(z/z0). The carrier phase at
   focus is then off by up to pi/4. The converter compensates for it.

5. **The function parser rejects an operator that is followed by a minus sign**, as in `x2>=-2.4`. Write `x2>=(-2.4)`.
