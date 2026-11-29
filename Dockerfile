FROM pytorch-2-9-cu129-ubuntu-2404-nvidia-580

WORKDIR /app
COPY req.txt .

# Instalacja tylko Twoich paczek bez ruszania preinstalowanego PyTorcha
RUN pip install --no-cache-dir -r req.txt \
    && python -c "import torch; assert torch.__version__.startswith('2.9'), f'Wrong torch version: {torch.__version__}'"

COPY . .
CMD ["python", "scripts/pretrain_llm_on_hf_dataset.py"]