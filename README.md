# 🖥️ DEFECT_SCAN.EXE

Industrial visual defect detection that learns from **good products only**. A PatchCore-style pipeline in PyTorch with a frozen Wide ResNet-50-2 backbone and a retro Gradio demo.

![Demo](demo.png)

**Live demo:** https://huggingface.co/spaces/safeerai/anomaly-detection · **Blog:** https://safeer-zubair.github.io/industrial-defect-detection/industrial-visual-defect-detection.html

## The problem
Factories see thousands of good parts and very few defective ones, and the next defect may be one nobody has seen. So instead of teaching a classifier what defects look like, this model learns what *normal* looks like and flags anything unusual.

## How it works
1. Extract patch features from `layer2` and `layer3` of an ImageNet-pretrained network (no training).
2. Store the features of good images in a memory bank.
3. Shrink the bank to 1% with greedy coreset selection.
4. Score each new patch by its distance to the nearest stored patch.
5. The highest patch score decides the verdict, and all scores form the heatmap.

The threshold is the 99th percentile of scores from held-out good images. Image scoring is simplified compared with the PatchCore paper (no re-weighting).

## Results (MVTec AD)

### Bottle
| Memory bank | Image AUROC | Pixel AUROC | PRO | False alarms | Missed | ms/image |
|---|---|---|---|---|---|---|
| Greedy 10% | 1.000 | 0.986 | 0.938 | 1 | 0 | 25.2 |
| **Greedy 1%** | **1.000** | **0.986** | **0.939** | **0** | **0** | **15.3** |
| Random 1% (3 seeds) | 0.996-1.000 | 0.986 | 0.941-0.944 | 0-1 | 1-3 | 15.2-18.4 |

### Screw (greedy 1%)
| Scoring | Image AUROC | Pixel AUROC | PRO | False alarms | Missed |
|---|---|---|---|---|---|
| Whole image | 0.958 | 0.974 | 0.885 | 0 | 82 |
| Foreground only\* | **0.966** | **0.976** | **0.926** | 2 | **31** |
| Random 1%, whole image (3 seeds) | 0.515-0.568 | 0.963-0.968 | 0.849-0.864 | 0-3 | 101-112 |

\*Added **after** seeing test results, so it still needs checking on fresh data.

## What I learned
- On `bottle`, a 10× smaller greedy bank was as good as the larger one, and faster.
- Random selection did worse at detection, dramatically so on `screw`.
- One speck on the background of a single held-out image inflated the `screw` threshold.
- A high pixel AUROC can hide poor image-level detection.

## Limitations
- About a quarter of defective screws are still missed.
- Only two categories, and small held-out sets for thresholds.
- Expects photos taken like MVTec AD's. Other views or lighting will likely be flagged.

## Future work
Higher input resolution, calibration on more good images, more categories, and comparison with PaDiM.

## Run it
The full experiments are in `anomaly_detection.ipynb` (built in Google Colab).

To run the demo locally, download `bottle.pt` and `screw.pt` from the Space into this folder, then:

```bash
pip install -r requirements.txt gradio spaces
python app.py
```

## Credits and license
- Dataset: [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), CC BY-NC-SA 4.0. Heatmaps and any sample images here are modified from it.
- Method: Roth et al., *Towards Total Recall in Industrial Anomaly Detection* (PatchCore).
- Code: MIT. The model banks and dataset images are not covered by it.

**Safeer Zubair** · [GitHub](https://github.com/safeer-zubair) · [LinkedIn](https://linkedin.com/in/safeer-zubair-8a248a436)
