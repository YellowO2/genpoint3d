# SurGe

Source: arXiv 2605.31577. TeX in source/.

What it does

Point-map model that says streetlamps, signs and chair legs come out bent because of convolutional decoders; replaces them with a neighbourhood-attention decoder and a point gradient matching loss (the loss Pi4 uses).

How much was read

TeX: intro, method, tab/decoder.tex and the loss ablation. No code found.

What it says is the cause (23 Dec 2026)

Streetlamps, signs and chair legs "often emerge bent or oscillatory in 3D", worse when thinner and when the background is farther; "not a 2D edge-localization problem but a 3D shape problem". Two causes are argued, not proven apart: losses averaged over all points hardly see it, and a convolutional decoder mixes foreground and background in one small neighbourhood. The loss helps "but does not remove the main failure mode". No score on thin things alone: the thin claim rests on pictures.

Decoder swapped, same ViT-L and loss (tab/decoder.tex), local AbsRel % / point normal error in degrees

| decoder | ETH3D | iBims | Sintel | DIODE |
| --- | --- | --- | --- | --- |
| ViT (as Pi3) | 4.12 / 23.6 | 4.13 / 21.5 | 9.29 / 32.3 | 6.25 / 18.7 |
| DPT (as VGGT) | 3.25 / 20.3 | 3.58 / 18.5 | 8.42 / 28.3 | 5.06 / 14.9 |
| ConvStack (MoGe) | 3.04 / 19.5 | 3.49 / 17.3 | 8.11 / 26.9 | 4.93 / 13.3 |
| ConvStack-L | 2.94 / 18.8 | 3.44 / 16.9 | 8.15 / 25.4 | 4.82 / 12.5 |
| neighbourhood attention | 2.66 / 18.3 | 3.33 / 16.5 | 7.66 / 24.5 | 4.63 / 12.0 |

Loss swapped, attention decoder kept, local AbsRel %, none / normal / log-depth gradient / point gradient: ETH3D 2.81 / 2.87 / 2.78 / 2.66; Sintel 7.97 / 7.97 / 7.86 / 7.66.

Others on thin things, read the same day

- VisTa3D (2608.20740, tab:depth_results), real thin objects with laser-scanned truth, AbsRel whole image vs on the object: VGGT 0.215 vs 0.262 with median scale, 0.202 vs 0.321 with a linear fit; UniDepth V2 0.395 vs 0.695. Scale alignment does not fix it. Its fix is touch sensing. DA3 not tested.
- MoGe-3 (2607.17967), local delta0.01 inside a thin-structure mask: DA3 44.7, Depth Pro 45.2, MoGe-2 46.6, MoGe-3 ViT-L 55.9, ViT-G 56.8. In its ablation the 3D refiner gives 55.1 and a 2D one 47.0. The strongest direct number.
- DDOS (2312.12494), drone views, old models, AbsRel of BinsFormer: wires 0.945, poles and streetlights 0.216, buildings 0.137, vehicles 0.141.
- UCorr (2509.14989): segmenting the wire beside its depth, over frames: wire AbsRel 0.606 to 0.564.
- Fin3R (2511.22429): decoder frozen, encoder fine-tuned by distilling MoGe; sharper boundaries but still below MoGe; no thin score.
- HD-VGGT (2603.27222): a high-resolution branch; thin things in pictures only.
