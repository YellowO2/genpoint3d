# IGGT (23 Dec 2026)

ICLR 2026. TeX read in parts; the code is in this folder, not read for this question.

What it is: a VGGT-like network with a geometry head and a head giving each pixel 8 numbers for which object, trained together, pull and push across views.

- In a picture of those numbers, "multiple instances with the same category exhibit similar yet distinguishable colors in the PCA space". Seen, not measured.
- Depth against VGGT, AbsRel / tau: ScanNet 1.90 / 83.71 against 1.84 / 83.60 (tab:scannet), ScanNet++ 2.61 / 85.66 against 2.75 / 85.41 (tab:scannet++). They credit "mutual enhancement", but never train the same thing without the object loss.
- Nothing on thin things.
