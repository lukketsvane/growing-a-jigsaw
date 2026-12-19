# Reconstructing the phase field

Jesse Louis-Rosenberg, Alec Resnick and Jessica Rosenkrantz describe
[Multiphase numerical modeling of dendritic solidification for jigsaw puzzle generation](https://n-e-r-v-o-u-s.com/education/papers/nervousSystem_2012-jigsaw-puzzle-paper.pdf)
(2012). The implementation in [scripts/phase.py](scripts/phase.py) is an
independent reconstruction of the equations. No original product drawings,
software or proprietary parameter sets were used. This baseline measures
how one numerical implementation transfers to our drawing task. The source
work primarily addresses cut style.

## From equations to code

1. Give each piece its own activator, phase and temperature. Rasterize the
   supplied poses on the same grid as the network. The authors also describe
   reusing five phases to save computation. Unique phases avoid cross-talk.
2. Start the activators on the silhouettes. Apply the five-point Laplacian
   with zero normal flux, activation and inhibition (11). Clip to [0,1] and
   stop each board as soon as the largest concentration at every available
   site reaches the threshold. Assign each site to its strongest activator.
3. For each phase, add two sine waves to its signed distance, with independent
   random directions and offsets, then take the winner. Wavelengths are
   0.89 and 0.245 times the nominal piece pitch. Amplitudes are 0.089 and
   0.029 pitches multiplied by the noise setting. Use the board seed.
4. Initialize phase to 1 and temperature to −T₀ in the winning region, and
   to 0 and +T₀ elsewhere. Evolve (5–10) by forward Euler with equilibrium
   temperature 0 and latent heat 1. Negative phases are clipped and each
   pixel is normalized to unit total phase before updating temperature.
   A fixed illustration, if supplied, acts as a reflecting wall.
5. Apply the same bicubic upsampling, connected-region projection, tracing
   and validation used by the learned scorer. Trials with a vanished label
   count as failures. No labels are pinned in the matched benchmark.

We supply the grid, a hard stopping threshold, activator bounds, the perturbation
law, integration times, normalization and numerical constants where the article
does not determine them. See the immutable settings in `Physics` and `STYLES`.
The default step is 0.16 on a unit grid, with μ = 0.46, ν = 0.08, threshold
0.22, ε = 0.67, τ = 0.47, α = 0.90, γ = 8, T₀ = 0.65 and 100 steps.

## A sign that matters

Equation (8) prints the arithmetic mean of the two thermal biases. The
printed pair contribution to phase i is

    pᵢ pⱼ [pᵢ − pⱼ + (mᵢ + mⱼ)/2].

The two thermal contributions have the same sign when the pair is
reversed. Their sum need not vanish, despite the unit-mass constraint.
For a pair of exactly opposite temperatures and odd m, the thermal
bias also cancels. We retain the printed form in the paper series,
renormalize each update and report a separate antisymmetric variant
that uses (mᵢ − mⱼ)/2. This changes the model. We do not infer which
formula the studio ran. The cold series uses the difference form.

The `front` and `disturbed` controls stop before phase evolution. The
`*-seed` variants keep the initial activator on. The `*-dist` variants
and `paper-sdf` supply the signed-distance partition. `paper-route` and
`paper-guide` instead initialize from the analytic shortest-path bids at
strength 1.1 and crossing cost 1. These comparisons separate the effect of
the starting boundaries from subsequent growth.

The tests compare the linear-time reduction against a direct sum over every
pair, verify total enthalpy in the numerical update, check a reflecting
boundary and verify the stopping rule on two different boards.
