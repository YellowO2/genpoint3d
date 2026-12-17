# Mesh4D

Source: arXiv 2601.05251, https://arxiv.org/abs/2601.05251. Code not checked.

What it does

Monocular video of one deforming object to an animated mesh. The canonical shape is a Hunyuan3D 2.1 VecSet latent from the first frame only; a second diffusion model, built on the Hunyuan3D 2.1 shape DiT, generates a deformation latent while cross-attending to the video frames.

Verbatim

- Sec 3: "The model uses a VAE to map the 3D mesh $\mesh$ to a compact latent code  $\latent^s$ based on the VecSet representation~\cite{zhang20233dshape2vecset}."
- Sec 3: "Note that this latent 3D reconstruction model is only used to reconstruct the \emph{static} mesh $\mesh_1$ from the first frame $\image_1$, which is used as the reference view for both geometry and texture."
- Fig (deformation pipeline): "We build it based on HY3D 2.1~\cite{hunyuan3d2025hunyuan3d21} shape diffusion model with additional spatial and temporal embedding as well as cross attention layer to condition the deformation field generation on the canonical mesh and input video."

For our design

Shape is not updated over frames: it is fixed from frame 1, and only motion uses the whole video.

How much was read

TeX: Sec 3 method, greps only (17 Dec 2026).
