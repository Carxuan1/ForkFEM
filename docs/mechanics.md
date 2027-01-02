# Cantilever model and limits

For two-way sphere contact and the plate's energy and momentum checks, see [Ball impact](impact.md). The [operator index](operators.md) distinguishes general routines from the uniform-grid solver.

All solver values use m, kg, s, Pa and J. The viewer converts displacement to mm and time to ms. The domain is one rectangular parallelepiped with all three displacement components fixed on the face at x = 0. Other faces are traction free. There is no body force, contact, material damping or damage. A velocity field excites free vibration.

## Space and time

Connectivity follows the Cartesian product of the local corner coordinates, with z fastest. Each regular eight-node brick uses the trilinear shape functions and eight Gauss points at the sign combinations of ±1/√3 in the natural cube. The strain vector uses engineering shear in xy, yz, zx order. The isotropic stiffness uses the Lamé constants. Each incident cell contributes one eighth of its mass to each corner. The code constructs a single 24 × 24 element stiffness matrix and applies its action to all cells on this uniform mesh.

For an unconstrained component, the stored state at step n is displacement uₙ and incoming half-step velocity vₙ₋½. Define diagonal mass M and assembled stiffness K.

```text
aₙ       = −M⁻¹ K uₙ
vₙ₊½     = vₙ₋½ + Δt aₙ
uₙ₊₁     = uₙ + Δt vₙ₊½
vₙ       = vₙ₋½ + ½ Δt aₙ
```

The fixed face has inverse mass zero in the update and must stay exactly at rest. The initial displacement is zero. With s = x/L, the bending profile has a z component s²(3−s)/2 plus a linear sectional rotation in x. The torsion profile rotates each section by an amount proportional to s. The axial profile is sin(πs/2) along x.

The stability estimate uses the maximum absolute row sum of the element stiffness divided by its mass share. At a global free row, summing the incident cell row bounds and dividing by their total mass cannot exceed this maximum. This bounds the spectral radius of the mass-normalized stiffness. The step is twice the safety factor divided by the square root of this bound. The default factor is 0.8. Refinement and dispersion still matter.

## The intervention

Let p be the initial velocity profile at unit speed and vₙ the centered velocity at the checkpoint. The controller computes

```text
α = (pᵀ M vₙ) / (pᵀ M p)
```

The three child states inherit uₙ exactly and add −αp, 0 or +αp to vₙ₋½. Acceleration at the boundary is unchanged, so the centered velocity changes by the same amount. These are imposed distributed initial-velocity changes, not a modeled point actuator. The corresponding kinetic energy change for an increment βp is β pᵀ M vₙ + ½ β² pᵀ M p. Equal and opposite velocity increments need not have equal work. Comparisons use the same starting state and time grid.

Bending reports the mean free-end z displacement, axial motion reports mean free-end x displacement, and torsion reports mean z displacement along the free-end edge at maximum y. The score is the largest absolute sampled value including the shared starting displacement. Ties use relative and absolute tolerances of 10⁻¹⁰ and 10⁻¹⁴ m. This is a two-action comparison under an explicit objective, with no optimal-control guarantee.

## What the energy check measures

The free, linear, undamped leapfrog update conserves the following discrete quadratic form in exact arithmetic.

```text
E* = ½ vₙ₋½ᵀ M vₙ₋½ + ½ uₙᵀ K (uₙ − Δt vₙ₋½)
```

The reviewer computes E* from the stiffness action at every saved frame, and separately integrates the strain bilinear form at the first and last saved states without multiplying by K. The intervention changes the energy. Each segment has its own post-intervention reference. This check is distinct from constancy of the usual continuum mechanical energy.

The reviewer flags relative drift or endpoint disagreement above 10⁻⁸ using a reference floor of 10⁻¹⁸ J. It also checks for nonpositive corner determinants of I + ∇u and a corner displacement-gradient Frobenius norm above 0.02. The gradient limit is a conservative example policy for a linearized model. It includes rotation and is not a material failure criterion. These checks use stored samples. They cannot certify behavior between samples or validate general deformed hexahedra. For the general validity problem see [Johnen, Weill and Remacle](https://arxiv.org/abs/1706.01613).

## CUDA

Each thread owns one global displacement component. It gathers up to eight incident elements in fixed local-corner order, evaluates their stiffness rows and updates a private half velocity. Old and new displacements use alternating buffers. Both backends use FP64. The reference sums and device sums can round differently. The host performs file management and review. The device runs the time steps between samples. See [step.cu](../forkfem/step.cu), [cuda.py](../forkfem/cuda.py) and the [NVRTC documentation](https://docs.nvidia.com/cuda/nvrtc/index.html).

## Reproduction parameters

| Quantity | Bending example |
|---|---|
| Length × width × thickness | 0.24 × 0.06 × 0.03 m |
| Cells | 24 × 6 × 3, giving 432 Hex8 and 700 nodes |
| Young's modulus, Poisson ratio, density | 70 GPa, 0.30, 2700 kg/m³ |
| Profile amplitude | 0.85 m/s |
| Time step | about 0.989475 µs |
| Fork time | step 160, about 0.158316 ms |
| Samples | 16 steps apart, up to step 2400 |

These are illustrative inputs. No experimental data are bundled.
