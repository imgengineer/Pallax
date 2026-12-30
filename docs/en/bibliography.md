> **Language / 语言**: [简体中文](../bibliography.md) | **English** · [Docs Home](index.md)

# Bibliography

Foundational papers implemented or referenced in `pallax`.

---

## Core SfM, MVS & Global SfM

```bibtex
@inproceedings{schoenberger2016sfm,
  author    = {Sch\"{o}nberger, Johannes Lutz and Frahm, Jan-Michael},
  title     = {Structure-from-Motion Revisited},
  booktitle = {Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2016},
}

@inproceedings{schoenberger2016mvs,
  author    = {Sch\"{o}nberger, Johannes Lutz and Zheng, Enliang and Pollefeys, Marc and Frahm, Jan-Michael},
  title     = {Pixelwise View Selection for Unstructured Multi-View Stereo},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2016},
}

@inproceedings{schoenberger2016vote,
  author    = {Sch\"{o}nberger, Johannes Lutz and Price, True and Sattler, Torsten and Frahm, Jan-Michael and Pollefeys, Marc},
  title     = {A Vote-and-Verify Strategy for Fast Spatial Verification in Image Retrieval},
  booktitle = {Asian Conference on Computer Vision (ACCV)},
  year      = {2016},
}

@inproceedings{pan2024glomap,
  author    = {Pan, Linfei and Barath, Daniel and Pollefeys, Marc and Sch\"{o}nberger, Johannes Lutz},
  title     = {Global Structure-from-Motion Revisited},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2024},
}
```

## Minimal Geometric Solvers

- **5-Point Essential Matrix**: Nistér, D., *"An Efficient Solution to the Five-Point Relative Pose Problem"*, TPAMI 2004.
- **Lambda-Twist P3P**: Persson, M. & Nordberg, K., *"Lambda Twist: An Accurate Fast Robust Perspective Three Point (P3P) Solver"*, ECCV 2018.

## Local Features, Matchers & Vision Foundation Models

- **SIFT**: Lowe, D. G., *"Distinctive Image Features from Scale-Invariant Keypoints"*, IJCV 2004.
- **RootSIFT**: Arandjelović, R. & Zisserman, A., *"Three Things Everyone Should Know to Improve Object Retrieval"*, CVPR 2012.
- **DSP-SIFT**: Dong, J. & Soatto, S., *"Domain-Size Pooling in Local Descriptors"*, CVPR 2015.
- **SuperPoint**: DeTone, D., Malisiewicz, T., & Rabinovich, A., *"SuperPoint: Self-Supervised Interest Point Detection and Description"*, CVPRW 2018.
- **ALIKED**: Zhao, X. et al., *"ALIKED: A Lighter Keypoint and Descriptor Extraction Network via Deformable Transformation"*, IEEE TIM 2023.
- **LightGlue**: Lindenberger, P., Sarlin, P.-E., & Pollefeys, M., *"LightGlue: Local Feature Matching at Light Speed"*, ICCV 2023.
- **DINOv2**: Oquab, M. et al., *"DINOv2: Learning Robust Visual Features without Supervision"*, TMLR 2024.
- **DINOv3**: Siméoni, O. et al., *"DINOv3"*, Meta AI 2025.
- **RoMa v2**: Edstedt, J. et al., *"RoMa v2: Harder, Better, Faster, Stronger Dense Feature Matching"*, 2025.

## Surface Reconstruction

- **Screened Poisson**: Kazhdan, M. & Hoppe, H., *"Screened Poisson Surface Reconstruction"*, ACM TOG 2013.
- **Delaunay Visibility Meshing**: Labatut, P., Pons, J.-P., & Keriven, R., *"Robust and Efficient Surface Reconstruction from Range Data"*, CGF 2009.
