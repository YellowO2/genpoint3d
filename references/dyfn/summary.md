# DyFN

Source: arXiv 2605.25308, CC BY 4.0

What it does

A small module on MoGe that holds scale and shift frame to frame.

Details, copied from the old README

- DyFN (2605.25308, CC BY 4.0): a small module on MoGe that holds scale and shift frame to frame; Bonn 0.044, KITTI 0.062; its 500-frame scale plot has no numbers. Evidence that frame-to-frame scale is the weak part, not a fix at 1%.

Quotes (via the page summaries, not checked in the PDFs): "temporal inconsistency is largely driven by frame-to-frame scale-shift instability" (DyFN, Section 1). "We assume the model can learn to estimate depth for dynamic pixels" (VGGT-Omega, Appendix A.4). "the model's performance drops significantly in the presence of strong motion blur" (VGGT-Omega, Appendix C). Aria glasses move fast and blur, so this one matters.

For our design

Evidence that frame-to-frame scale is the weak part, not a fix at 1%.

How much was read

Through a summariser (5 Dec 2026).
