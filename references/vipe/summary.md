# ViPE

Source: arXiv 2508.10934

What it does

Dense bundle adjustment on DROID flow with a metric depth prior; ViPE-Long keeps memory flat.

Details, copied from the old README

- ViPE (arXiv 2508.10934, README 5 Dec): dense bundle adjustment on DROID flow, with a metric depth prior; Depth Pro 2 (16 FPS L) or Depth Anything 3 as the prior; ViPE-Long (metrictrail, Nov 2026) keeps memory flat. Apache-2.0 code; MetricTrail weights non-commercial. Paper (arXiv HTML v1, Sonnet read 6 Dec: abstract and Sections 1 to 3 verbatim; Tables 1, 2 via a page summary, unchecked): Table 1 TUM-RGBD ATE cm, Freiburg1 static / Freiburg3 dynamic: ViPE 3.6 / 1.5, VGGT 8.4 / 12.9, MegaSaM 7.0 / 1.5, DROID-SLAM 4.4 / 2.7, MASt3R-SLAM 6.8 / 7.6; focal error deg 1.8 / 0.6 vs VGGT 11.1 / 10.1. Table 2 ATE m, KITTI / RDS: ViPE 9.2 / 5.0, VGGT 23.8 / 5.7, MegaSaM 25.4 / 9.3. No VGGT-Omega, Pi3 or Sintel pose test. Its prior in all tables is Metric3Dv2, not Depth Pro 2: "we choose Metric3dv2 consistently" (3.2.3, footnote). "runs at 3-5FPS on a single GPU" (abstract, RTX 5090, 640x480).

- Recheck 6 Dec (Sonnet, about 5 searches and 8 page reads through a summariser, numbers unchecked): nothing found clearly better than ViPE as a package (pose, focal, dense metric depth, flat memory in ViPE-Long). ViPE v1.2.0 (Jun 2026) is 2.7 times faster. WildPose code and weights are out (GradientSpaces/WildPose, Apache-2.0), poses only, no sign of dense depth. No candidate is tested on ADT or Aria. Rival (fable): on dynamic TUM, ViPE, MegaSaM and WildPose tie, so the papers do not decide our case; ViPE masks movers by class, so hands and carried things may corrupt its pose; its metric scale is only the prior's. The deciding test is all three (ViPE with Depth Pro 2, VGGT-Omega scaled by Depth Pro 2, WildPose) on the 12 ADT clips, scored by static APD from tool depth and pose alone, plus focal and scale error per clip.

- Metrics (paper Section 4, read from its TeX on 9 Dec): ATE, RTE in cm and RRE in degrees after optimal rigid alignment; focal error as the absolute field-of-view difference.

For our design

A candidate for the camera and metric depth step, to test with Depth Pro 2 on the 12 ADT clips.

How much was read

README 5 Dec 2026; paper arXiv HTML v1 read by Sonnet on 6 Dec (abstract and Sections 1 to 3 verbatim, Tables 1, 2 via a page summary, unchecked).
