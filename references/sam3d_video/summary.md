# SAM 3D-Video (Jesslen et al., Freiburg, CVPR 2027 submission)

Source: arXiv 2612.12129, https://arxiv.org/abs/2612.12129, project page genintel.github.io/SAM3D-V. Code and weights not found.

What it does

Turns a frozen SAM 3D Objects into an online video model. Per object it carries the previous frame's latent and a per-voxel record of what has been seen (occupied or free). Each new frame starts from the previous latent (warm start), and the voxels the record marks as observed are held while the rest is generated freely (partial forcing). Only a linear visibility probe is trained.

Verbatim

- Abstract: "Concretely, \ours starts each frame from the previous frame's latent (\emph{warm start}) and accumulates the decoded visibility over the video; through \emph{partial forcing}, it then holds the shape tokens that this evidence marks as observed and lets all the others be generated freely."
- Abstract: "\ours requires no fine-tuning and consumes nothing beyond what \samthreed already takes as input."
- Sec 1: "\ours never fine-tunes \samthreed: its only trained component is the visibility probe, trained once and offline."
- Sec 3 (Accumulating visibility evidence): "Together with the previous latent, this record is the only state carried across frames."
- Sec 3 (Warm start): "Every later frame is initialised from the last accepted frame rather than from noise, in the manner of SDEdit"
- Sec 3 (probe labels): "On \dtc the scanned geometry replaces the pointmap, giving exact labels."

Table 2 (tables/baselines.tex), accuracy on DTC (105 videos of scanned objects, F@1 in percent, CD in cells):

| Method | online | F@1 | CD |
|---|---|---|---|
| MV-SAM3D (cameras and depth, offline) | no | 70.6 | 0.97 |
| ReconViaGen (cameras, trained, optim.) | no | 73.8 | 0.93 |
| SAM 3D, oracle best frame | - | 76.3 | 0.85 |
| SAM 3D per frame | yes | 55.7 ±11.6 | 1.59 |
| Lift4D's prior (warm start only) | yes | 64.0 ±1.9 | 1.22 |
| Stream3D (chunks of 8) | yes | 62.5 ±6.8 | 1.46 |
| SAM 3D-Video | yes | 67.2 ±0.5 | 1.05 |

Consistency on CO3D (Sec 4.3): "the consecutive agreement rises from $0.49$ to $0.99$, texture consistency from $18.8$ to $29.9$\,dB".

For our design

The closest work to a per-object memory built over a video and decoded into a whole shape: the memory is SAM 3D's own latent plus a seen/free voxel record, not a learned compressed code. Still below the best single frame (67.2 vs oracle 76.3).

How much was read

TeX: abstract, Sec 1, Sec 3 (evidence, warm start), Sec 4.3, Table 2, supplement comparison paragraph (17 Dec 2026).
