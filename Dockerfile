FROM pytorch/pytorch:2.9.0-cuda12.6-cudnn9-runtime

WORKDIR /app
COPY req.txt .

# Instalacja tylko Twoich paczek bez ruszania preinstalowanego PyTorcha
RUN pip install --no-cache-dir -r req.txt \
    && python -c "import torch; assert torch.__version__.startswith('2.9'), f'Wrong torch version: {torch.__version__}'"

COPY . .
CMD ["python", "scripts/pretrain_llm_on_hf_dataset.py"]