# TripoSG (VAST, 2025), read for its scaling ablation only

Rectified-flow transformer on a vecset VAE latent, up to 1.5B parameters.

Key numbers (Ablation, Table diffusion_scaling_abaltion, Normal-FID, lower better; 975M model, 300K steps on a filtered 180K Objaverse set)
- Tokens 512: 9.47; 2048: 8.38; 4096: 8.12; 4096 with MoE: 7.94.
- Same, full TripoSG data, model and resolution: 3.36.
- Quote: "improvement from the increased high-quality data size surpasses that from higher resolution". Data (7.94 to 3.36) is the largest single step.

For us: the only 3D generator paper with a data step that is cleanly bigger than model or resolution steps, but sizes are 1B and 180K+ objects. Nothing near 7,000 objects.

Read: ablation section. Not read: the rest.
