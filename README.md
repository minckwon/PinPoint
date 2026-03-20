<div align="center">

# Focus, Don’t Prune: Identifying Instruction-Relevant Regions for Information-Rich Image Understanding

**Mincheol Kwon**<sup>1</sup>, **Minseung Lee**<sup>1</sup>, **Seonga Choi**<sup>1</sup>, **Miso Choi**<sup>1</sup>, <br>
**Kyeongjin Oh**<sup>2</sup>, **Hyunyoung Lee**<sup>2</sup>, **Cheonyoung Park**<sup>2</sup>, **Yongho Song**<sup>2</sup>, <br>
**Seunghyun Park**<sup>3†</sup>, **Jinkyu Kim**<sup>1,4†</sup>

<sup>1</sup>Korea University &nbsp;&nbsp; <sup>2</sup>KT Corporation &nbsp;&nbsp; <sup>3</sup>Soongsil University &nbsp;&nbsp; <sup>4</sup> Kakao Mobility

</div>

---

## 📢 News
* Our paper has been accepted to **CVPR 2026**! 🎉
* **[2026-03-20]** Code and models for **PinPoint** are released! 🔥

## ✨ Highlights
* **Instruction-Aware Region Selection:** Unlike previous pruning methods, PinPoint identifies regions relevant to the specific user instruction.
* **Information-Rich Understanding:** Maximizes performance on high-resolution benchmarks by preserving critical visual details.
* **Versatile Architecture:** Applicable to various MLLM backbones like LLaVA-NeXT and Qwen2-VL.

## 🎯 Fewer Tokens, Higher Accuracy
<div align="center">
<img src="assets/teaser.png" width="60%">
</div>

Existing token pruning methods rely on attention weights to discard visual tokens, but attention maps can be unreliable — often removing task-critical information and causing hallucinations. **PinPoint takes the opposite approach**: instead of pruning tokens after the fact, it first *identifies instruction-relevant image regions* and then extracts fine-grained visual features only from those regions. This leads to a compact set of tokens that is richer in answer-relevant information — **fewer tokens, higher accuracy**.


## 🌈 Qualitative Results
![Qualitative Results](assets/qualitative_results.png)
> Visualization of instruction-relevant regions identified by PinPoint.

## 📈 Quantitative Results
![Quantitative Results](assets/quantitative_results.png)

---

## 🛠️ Usage

### 1. Clone Repository
Clone this repository and navigate to the PinPoint folder.

```bash
git clone https://github.com/minckwon/PinPoint.git
cd PinPoint
```

### 2. Dataset Preparation
Please refer to the **Dataset README** for downloading and organizing InfoVQA, SPDocVQA, MPDocVQA, and GQA datasets.

👉 **[Go to Dataset Preparation Guide](./PinPoint-Dataset/README.md)**

### 3. Installation & Environment
We provide separate installation guides for LLaVA-NeXT and Qwen2-VL backbones. Please follow the instructions in the respective directories.

* **For LLaVA-NeXT Backbone:**
    * 👉 **[Setup Guide for PinPoint-LLaVA](./PinPoint-LLaVA/README.md)**
* **For Qwen2-VL Backbone:**
    * 👉 **[Setup Guide for PinPoint-Qwen](./PinPoint-Qwen/README.md)**

---

### 4. Training & Inference

#### 🟢 PinPoint in LLaVA-NeXT

**Training**
```bash
# Script is written for InfoVQA
bash PinPoint-LLaVA/llava_next_pinpoint_train.sh
```

**Inference**
```bash
# Script is written for InfoVQA
python PinPoint-LLaVA/llava_next_pinpoint_inference.py
```

<br>

#### 🔵 PinPoint in Qwen2-VL

**Training**
```bash
# Script is written for InfoVQA
bash PinPoint-Qwen/qwen_pinpoint_train.sh
```

**Inference**
```bash
# Script is written for InfoVQA
python PinPoint-Qwen/qwen_pinpoint_inference.py
```

---

## 🙏 Acknowledgements
This project is based on [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT) and [Qwen2-VL](https://github.com/QwenLM/Qwen2-VL). We thank the authors for their great works.

<!-- ## ✏️ Citation
If you find our work useful in your research, please consider citing:

```bibtex
@inproceedings{kwon2026focus,
  title={Focus, Don’t Prune: Identifying Instruction-Relevant Regions for Information-Rich Image Understanding},
  author={Kwon, Mincheol and Lee, Minseung and Choi, Seonga and Choi, Miso and Oh, Kyeongjin and Lee, Hyunyoung and Park, Cheonyoung and Song, Yongho and Park, Seunghyun and Kim, Jinkyu},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```
-->