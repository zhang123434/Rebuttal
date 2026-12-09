# Install Python 3.11. We used Python 3.11.9 in our experiments.
pip install --upgrade pip
wget https://github.com/hiyouga/LLaMA-Factory/archive/refs/tags/v0.9.4.zip -O LlamaFactory-0.9.4.zip
unzip LlamaFactory-0.9.4.zip
cd LlamaFactory-0.9.4/
pip install -e ".[torch-npu,metrics]"
pip install absl-py
pip install --upgrade botocore boto3
pip install --upgrade cffi
pip install --upgrade  kiwisolver
pip install typing==3.7.4.3
pip install deepspeed==0.14.4
pip install torch_npu==2.8.0
pip install torchvision==0.23.0
pip install torchaudio==2.8.0
pip install decorator 
pip install soundfile
pip install transformers==4.57.1
pip uninstall vllm_ascend -y
pip uninstall vllm -y
