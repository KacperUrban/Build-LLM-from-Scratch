import argparse
import os
import sys
from dotenv import load_dotenv
import tiktoken
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from google.cloud import storage

from utils import setup_logging

sys.path.append(os.path.abspath(os.path.join(".")))

load_dotenv()

from src.ddp_utils import cleanup_distributed, init_distributed
from src.gpt import GPTModel
from src.pretraining import create_streaming_dataloader, train_llm

DEFAULT_MODEL_SAVE_PATH = "data/models/tinystories_pretrained"
DEFAULT_START_CONTEXT = "Every effort moves you"
DEFAULT_DATASET_NAME = "roneneldan/TinyStories"
DEFAULT_EXPERIMENT_NAME = "pretrain_tinystories"


def upload_to_gcs(local_path: str, gcs_uri: str) -> None:
    if not os.path.exists(local_path):
        raise FileNotFoundError(f"Brak pliku lokalnego do wysłania na GCS: {local_path}")

    without_scheme = gcs_uri.replace("gs://", "", 1).strip("/")
    if "/" in without_scheme:
        bucket_name, blob_name = without_scheme.split("/", 1)
    else:
        bucket_name = without_scheme
        blob_name = os.path.basename(local_path)

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    blob.upload_from_filename(local_path)
    print(f"Wysłano {local_path} -> gs://{bucket_name}/{blob_name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trening GPTModel na Vertex AI / CLI")

    # Model parameters
    parser.add_argument("--vocab-size", type=int, default=50257)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--emb-dim", type=int, default=768)
    parser.add_argument("--n-heads", type=int, default=12)
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--qkv-bias", action="store_true", help="Włącza bias w QKV")
    parser.add_argument("--drop-rate-mha", type=float, default=0.1)
    parser.add_argument("--drop-rate-shortcut", type=float, default=0.1)
    parser.add_argument("--drop-rate-embedding", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=123)

    # Data and dataloader
    parser.add_argument("--dataset-name", type=str, default=DEFAULT_DATASET_NAME)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)

    # Optimizer and learning rate scheduler
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--num-epoch", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--initial-warmup", type=float, default=0.000001)
    parser.add_argument("--peak-lr", type=float, default=0.0001)
    parser.add_argument("--amp", action="store_true", help="Enable Automatic Mixed Precision (AMP) training")
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    # Evaluation and saving
    parser.add_argument("--start-context", type=str, default=DEFAULT_START_CONTEXT)
    parser.add_argument("--eval-iter", type=int, default=50)
    parser.add_argument("--eval-freq", type=int, default=100)
    parser.add_argument("--save-path", type=str, default=DEFAULT_MODEL_SAVE_PATH)
    parser.add_argument("--mlflow-experiment-name", type=str, default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--gcs-output-uri", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-freq", type=int, default=1000)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gpt_config_124m = {
        "vocab_size": args.vocab_size,
        "context_length": args.context_length,
        "emb_dim": args.emb_dim,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "qkv_bias": args.qkv_bias,
        "drop_rate_mha": args.drop_rate_mha,
        "drop_rate_shortcut": args.drop_rate_shortcut,
        "drop_rate_embedding": args.drop_rate_embedding,
    }
    if args.max_length > args.context_length:
        raise ValueError("--max-length nie może być większe niż --context-length")
    is_ddp = False
    try:
        is_ddp, rank, local_rank, world_size, device = init_distributed()
        is_main = rank == 0

        setup_logging(rank=rank, log_file=f"pretrainer_rank{rank}.log")
        
        torch.manual_seed(args.seed + rank)

        model = GPTModel(gpt_config_124m).to(device)

        if is_ddp:
            model = DDP(model, device_ids=[local_rank], output_device=local_rank)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        tokenizer = tiktoken.get_encoding("gpt2")

        train_dataloader = create_streaming_dataloader(
            args.dataset_name,
            max_length=args.max_length,
            stride=args.stride,
            batch_size=args.batch_size,
            world_size=world_size,
            rank=rank,
        )
        valid_dataloader = create_streaming_dataloader(
            args.dataset_name,
            max_length=args.max_length,
            stride=args.stride,
            batch_size=args.batch_size,
            train_set=False,
            world_size=world_size,
            rank=rank,
        )

        _, _, _, _ = train_llm(
            model=model,
            train_dataloader=train_dataloader,
            val_dataloader=valid_dataloader,
            optimizer=optimizer,
            device=device,
            num_epoch=args.num_epoch,
            start_context=args.start_context,
            warmup_steps=args.warmup_steps,
            tokenizer=tokenizer,
            eval_iter=args.eval_iter,
            eval_freq=args.eval_freq,
            initial_warmup=args.initial_warmup,
            peak_lr=args.peak_lr,
            save_path=args.save_path if is_main else None,
            mlflow_experiment_name=args.mlflow_experiment_name if is_main else None,
            amp=args.amp,
            grad_accum_steps=args.grad_accum_steps,
            max_grad_norm=args.max_grad_norm,
            world_size=world_size,
            rank=rank,
            hf_repo=args.hf_repo,
            resume=args.resume,
            checkpoint_freq=args.checkpoint_freq,
        )

        if is_ddp:
            dist.barrier()  # Synchronize all processes before cleanup

        if is_main and args.gcs_output_uri:
            upload_to_gcs(os.path.join(args.save_path, "checkpoint.pt"), args.gcs_output_uri)
    finally:
        cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()