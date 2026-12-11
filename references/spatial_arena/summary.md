# SpatialArena

Source: arXiv 2611.32816

What it does

A benchmark study of 52 models on its own walking captures.

Details, copied from the old README

- SpatialArena (Tables 3, 7, 15, Section 5): VGGT-Omega first overall (87.4), then Pi3X (84.3). Video depth AbsRel on its own walking captures: VGGT-Omega 11.0%, video depth models 37 to 51%. But drift on short walks 66% for VGGT-Omega, 42 to 221% for feed-forward models; only Pi-Long (13.8% short, 27% large) and ABot-Recon stay under 50% on long ranges. Single networks hold scale badly over long walks; chunking with loops helps.

For our design

Single networks hold scale badly over long walks; chunking with loops helps. This bears on our 1% scale bar.

How much was read

Sections 3 to 5 and Tables 3, 7, 15 as HTML through a summariser (5 Dec 2026).
