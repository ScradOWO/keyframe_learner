# Published M-OWODB numbers

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 16, 2026

`m_owodb_published.csv` holds numbers copied by hand from the tables of the papers below, one row per method, task and
metric. The `source` column names the table. Where two papers print the same row (ORE, OW-DETR in the PROB and CAT tables),
the values were checked to agree. The files were read from the arXiv PDFs on 2026-11-24.

- Joseph, K J, Khan, S., Khan, F. S., Balasubramanian, V. N. Towards Open World Object Detection (ORE). CVPR 2021. arXiv:2103.02603.
- Gupta, A., Narayan, S., Joseph, K J, Khan, S., Khan, F. S., Shah, M. OW-DETR: Open-world Detection Transformer. CVPR 2022. arXiv:2112.01513.
- Zohar, O., Wang, K.-C., Yeung, S. PROB: Probabilistic Objectness for Open World Object Detection. CVPR 2023. arXiv:2212.01424.
- Ma, S., Wang, Y., Wei, Y., Fan, J., Li, T. H., Liu, H., Lv, F. CAT: LoCalization and IdentificAtion Cascade Detection Transformer for Open-World Object Detection. CVPR 2023. arXiv:2301.01970.

Gaps to read these rows with care:
- These systems train detectors (Faster R-CNN or Deformable DETR, ResNet-50 backbones, their own proposals or queries). Ours labels SAM boxes with a memory over frozen DINOv2 features. The gaps therefore do not isolate the memory.
- "ORE (no EBUI)" is the variant the later papers compare against. ORE with EBUI uses a held-out set of unknown images, which the OWOD setting does not allow.
- PROB and CAT print no WI or A-OSE for M-OWODB, so those cells are empty for them. Nothing was estimated.
- WI, A-OSE and U-Recall are not defined for Task 4, where all 80 classes are known.
