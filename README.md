# Multimodal Sarcasm Detection on MMSD2.0

An empirical study of multimodal sarcasm detection on **MMSD2.0** (Qin et al., *Findings of ACL 2023*), comparing text-only encoders (**BERT**), contrastive dual-encoders (**CLIP**), and Vision-Language Models (**LLaVA**) with pragmatic In-Context Learning and verifier-guided prompting.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pandas matplotlib pillow
```

## Data

Dataset files are excluded from Git via `.gitignore`. Download them from the [official MMSD2.0 repository](https://github.com/JoeYing1019/MMSD2.0) and place them as follows:

```text
data/
├── text_json_final/   # train.json, valid.json, test.json
└── dataset_image/     # Unzipped .jpg images from dataset_image.zip/.z01-.z03
```

![Sample posts from MMSD2.0](results/eda_samples.png)

## Reference

Qin, L., Huang, S., Chen, Q., Cai, C., Zhang, Y., Liang, B., Che, W., & Xu, R. (2023). *MMSD2.0: Towards a Reliable Multi-modal Sarcasm Detection System.* Findings of ACL 2023.