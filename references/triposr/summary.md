# TripoSR (2403.02151)

Feed-forward LRM: image to triplane NeRF to mesh, under 0.5 s on an A100. Trained on a curated CC-BY Objaverse subset. MIT licence, weights out.

GSO, CD / FS@0.1 / FS@0.2 / FS@0.5: TripoSR 0.111 / 0.651 / 0.871 / 0.980; TGS 0.122 / 0.637; OpenLRM 0.180 / 0.430; ZeroShape 0.160 / 0.489; One-2-3-45 0.227 / 0.382. OmniObject3D: CD 0.102, FS@0.1 0.677.

Hidden sides are the weak point: later papers (SPAR3D) show a regressor blurs them, and FlashVDM's ULIP-I/Uni3D-I table puts it at 0.064 / 0.143 against 0.13 / 0.315 for Hunyuan3D-2.
