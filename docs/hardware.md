# The hardware layer

Two models of the hardware around the planner. Neither changes the move rules or the
cost in [rules.md](rules.md).

## Ghost tweezers (`aodplan.waveform`)

**Tones to tweezers.** Each AOD axis is driven by a sum of RF tones. Deflection is
linear in frequency, with one lattice spacing per frequency step, so each tone
makes one line of light. Crossed AODs multiply: E(x, y) = X(x) Y(y), so there is a
tweezer at every pair of a row tone and a column tone.

**Saturation makes ghosts.** The drive of one axis is
s(t) = Σ a_k cos(2π f_k t + φ_k). We lump the RF amplifier and the AOD's diffraction
efficiency into one saturating response, sin(s). Near the carrier this keeps each
tone's phase and maps the envelope amplitude |z| to 2 J1(|z|), the standard
band-pass form of a memoryless nonlinearity. We evaluate it on a periodic time grid
and take an FFT, which gives every mixing product exactly. Only odd orders appear
near the carrier. The third-order products f_a + f_b - f_c sit at
x_a + x_b - x_c: on lattice sites, up to N - 1 sites past each edge of a block of
N tones.

**Calibration.** `AODDrive(im3_dbc=-30)` sets the drive so that two equal tones give
a 2f1 - f2 product at -30 dBc, the number a driver datasheet quotes. With more tones,
the same RF power is shared among them.

**Phases.** `"schroeder"` (φ_k = -π k² / N, the default), `"equal"` or `"random"`.
Equal phases make the drive peak at N times one tone's amplitude once per period,
which saturates the response. With 20 tones the strongest ghost is as bright as a
real tweezer. Schroeder phases keep the strongest ghost near -30 dB at any block size.

**Exposure.** All tones on an axis are swept together during a move, so the ghost
pattern moves rigidly with the aperture. In transit the aperture flies half a site
off the lattice, and its ghosts fall between atoms: a ghost half a site from an atom
delivers about 9 × 10⁻⁴ of its light for a 0.8 µm tweezer radius at 3 µm pitch.
`ghost_exposure` therefore counts light at pickup and drop-off only, for atoms
outside the aperture, and carries each atom's dose with it when it moves.

**Units and limits.** Dose is in units of one full tweezer for one pickup or
drop-off. The model gives ghost positions and relative intensities. It does not
convert dose into heating or loss, which depend on trap depth, wavelength and
switching speed. It assumes the tones sit on the lattice comb (whole or half sites)
and ignores the RF passband edges and frequency-dependent diffraction efficiency.

## A CNN for the FPGA (`aodplan.cnn`)

**Network.** A 3 x 3 convolution from 2 to C channels with ReLU, then four
residual blocks of two 3 x 3 convolutions each, dilated by 1, 2, 4 and 8 sites,
then a 1 x 1 convolution to 3 outputs: row shift, column shift, and a "used" score.
All layers are stride 1 with zero padding, and there is no pooling, normalisation
or fully connected layer, so the same weights run on any array size in a fixed
number of operations. Each output sees a 63 x 63 window.

**Teacher.** `straight_matching`: the minimum-total-Manhattan-distance matching of
atoms outside the target to empty target sites, with ties broken toward the largest
sum of squared shifts (straight moves). The tie-break never adds distance. It makes
the answer unique, which a network needs, and it routes into cheaper plans than an
arbitrary minimum-distance matching.

**Decoding.** Keep the n most confident outside atoms (n = empty target sites);
from most to least confident, each takes the free target site nearest to its
predicted landing. The result is always a complete, valid matching. The matching
is routed and batched like the `assignment` planner's.

**int8.** Weights: symmetric int8, one scale per output channel. Activations:
uint8, one scale per layer, from calibration examples. Convolutions accumulate
integers in 32 bits, and the only other operation is rescaling by a constant. The
input (0/1 images) is exact. `CNN.export_int8` writes integer kernels, scales,
biases, dilations and activation scales.

**Pretrained weights** (`cnn/weights/assign_c32.npz`): 32 channels, 74,691
parameters, 74,400 multiply-accumulates per site. Trained on 4,000 random arrays
(24-64 sites a side; bottom blocks, centred blocks and squares; 50-70% loading) for
30 epochs, about 21 minutes on two CPU cores.

**How good it is.**

| | small random arrays | storage zone 50 x 200 | centred square 100 x 100 |
|---|---:|---:|---:|
| CNN plan cost / teacher plan cost | 1.17 (20 tasks) | 1.28 (shot 0) | 1.43 (shot 0) |
| CNN plan cost / `assignment` | | 1.09 (20 shots) | 1.24 (10 shots) |
| int8 plan cost / float plan cost | | 1.05 | 1.00 |

After decoding, the CNN sends 57% of the atoms to exactly the teacher's site on small
arrays (79% within two sites), and 34-38% on the large ones (55-70% within two
sites). The plans lose most through batching:
small sideways errors break up rows of identical moves. The decoder's
straight-move preference (`bend_penalty`) recovers 15-25% of the plan cost.

**Speed.** One pass over 10,000 sites is 0.74 G multiply-accumulates. At an assumed
5 x 10^12 int8 multiply-accumulates per second that is about 150 µs. On a CPU, the
numpy version takes about 50 ms and the Hungarian matching it replaces 0.35-0.6 s.
Routing and batching still run on the CPU, in about 0.2 s.
