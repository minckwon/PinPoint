## Dataset Preparation

Please download the images and documents from the official websites below and organize them according to the directory structure.

### 1. Download Images & Annotations
- **InfoVQA, SPDocVQA, MPDocVQA**: Download from the [RRC Portal](https://rrc.cvc.uab.es/?ch=17&com=downloads).
- **GQA**: Download from the [GQA Official Website](https://cs.stanford.edu/people/dorarad/gqa/about.html).

### 2. Directory Structure
Please organize the dataset files as follows:

```bash
PinPoint
├── PinPoint-Dataset/
│   ├── InfoVQA/
│   │   ├── pinpoint_info_train_format.json
│   │   ├── pinpoint_info_train.json
│   │   ├── pinpoint_info_val.json
│   │   └── images/
│   ├── SPDocVQA/
│   │   ├── pinpoint_spdoc_train_format.json
│   │   ├── pinpoint_spdoc_train.json
│   │   ├── pinpoint_spdoc_val.json
│   │   └── documents/
│   ├── MPDocVQA/
│   │   ├── pinpoint_mpdoc_train.json
│   │   ├── pinpoint_mpdoc_val.json
│   │   └── images/
│   ├── GQA/
│   │   ├── pinpoint_gqa_train_format.json
│   │   ├── pinpoint_gqa_train.json
│   │   ├── pinpoint_gqa_val.json
│   │   └── images/
│   └── others/
```