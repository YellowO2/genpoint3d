# Pixels voting for their object: how small objects are weighted, sized and grouped

Read 23 Dec 2026. Code read, not run.

| Method | Small objects in the loss | Size | Resolution | Grouping |
|---|---|---|---|---|
| SpatialEmbeddings, 1906.11109 (my_loss.py, utils.py) | loops over objects, Lovasz on each object's outline over the whole image, divided by the object count: each object counts once | no real size; a grouping radius sigma per pixel, made to agree within the object | full image | best seed pixel is the middle, its own sigma decides who joins (over 0.5), repeat; under 128 px dropped |
| EmbedSeg, 2101.10033 (my_loss_3d.py) | the same, in x, y, z with 3 sigmas | same | microscopy volumes | same; middle is the medoid |
| Dille et al., 2409.13687 (TeX) | mean over each object's pixels, then mean over objects; mask loss per object too | none | several, coarse to fine | mean-shift on features at a fixed bandwidth, class-agnostic |
| Panoptic-DeepLab (configs, target_transforms.py, instance_post_processing.py) | weight 3 under 64x64 px, in the class loss only; offsets unweighted | none | full image targets | middles are peaks of a heatmap, one equal 8 px bump per object; each pixel joins the nearest |
| OCH3R, 2605.13018 sec 4 (TeX, no code) | none: "averaged over all foreground object pixels" | not predicted; from fitting coordinates to points (RANSAC-Umeyama) | full image | CLIP similarity to names, then DenseCRF |

SpatialEmbeddings ablation (Cityscapes val, AP): fixed radius 28.0, learned radius 38.7, plus learned middle 39.5, radius per axis too 40.5. The fixed radius has to suit the smallest object. The ablation is of the radius, not of the per-object weighting, which it never tests.
Licences: SpatialEmbeddings and EmbedSeg CC BY-NC 4.0, Panoptic-DeepLab Apache-2.0.

## One query or box per object, not voting

- WildDet3D, 2604.08626 (TeX): prompt or text to a 3D box; depth of the middle and w, h, l as logs, L1 per matched box, so each object counts once. Training code out, SAM licence.
- Boxer, 2604.05212 (TeX, boxernet.py): a 2D box to a 3D box; one Chamfer loss on box corners with a predicted uncertainty per object, sizes at least 5 cm. Halving 960 to 480 px drops mAP 0.518 to 0.466. The repo has inference only. Small objects (under 0.01 m3) are where most of its gap to CuTR is.
