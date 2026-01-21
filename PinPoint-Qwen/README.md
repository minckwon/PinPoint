## Environment Setup
Please follow the steps below to set up the environment for PinPoint in Qwen2-VL.

### 1. Navigation
Move to the project directory:
```bash
cd PinPoint-Qwen
```

### 2. Create Virtual Environment
Create and activate a new conda environment.
```bash
conda create -n pinpoint_qwen python=3.10 -y
conda activate pinpoint_qwen
```

### 3. Install Dependencies
Install the required packages.
```bash
pip install --upgrade pip
pip install torch==2.6.0 torchvision==0.21.0 deepspeed==0.17.1 triton==3.2.0 accelerate==1.7.0 torchcodec==0.2 peft==0.17.1
pip install transformers==4.57.3
pip install qwen-vl-utils==0.0.14
pip install flash-attn==2.7.4.post1
pip install matplotlib wandb anls
```