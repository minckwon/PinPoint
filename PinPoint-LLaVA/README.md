## Environment Setup
Please follow the steps below to set up the environment for PinPoint in LLaVA-NeXT.

### 1. Navigation
Move to the project directory:
```bash
cd PinPoint-LLaVA
```

### 2. Create Virtual Environment
Create and activate a new conda environment:
```bash
conda create -n pinpoint_llava python=3.10 -y
conda activate pinpoint_llava
```

### 3. Install Dependencies
Install the required packages.
```bash
pip install --upgrade pip
pip install -e ".[train]"
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
pip install flash-attn==2.5.8 --no-build-isolation
pip install accelerate==0.28.0 anls matplotlib
```