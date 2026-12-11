from contextlib import nullcontext
import os
import logging

from src.text_generation import (
    generate_simple_text,
    text_to_tokens_ids,
    tokens_ids_to_text,
)
from src.hf_conn import CheckpointUploader, load_checkpoint
from src.utils import safe_call
import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset
from torch.nn.parallel import DistributedDataParallel as DDP
from datasets import load_dataset
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
import mlflow

logger = logging.getLogger(__name__)

class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt)
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


class IterableGPTDataset(IterableDataset):
    def __init__(self, dataset, tokenizer, max_length, stride=None,
                 eos_token="<|endoftext|>", rank=0, world_size=1):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride if stride is not None else max_length
        self.eos_token = eos_token
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        num_workers = info.num_workers if info is not None else 1
        worker_id = info.id if info is not None else 0

        total_shards = self.world_size * num_workers
        shard_id = self.rank * num_workers + worker_id

        buffer = []
        for idx, item in enumerate(self.dataset):
            if idx % total_shards != shard_id:
                continue
            text = item["text"] + f" {self.eos_token} "
            buffer.extend(
                self.tokenizer.encode(text, allowed_special={self.eos_token})
            )
            while len(buffer) >= self.max_length + 1:
                yield (
                    torch.tensor(buffer[: self.max_length]),
                    torch.tensor(buffer[1 : self.max_length + 1]),
                )
                buffer = buffer[self.stride :]


def create_streaming_dataloader(
    dataset_name: str,
    max_length=256,
    stride=256,
    batch_size=4,
    num_workers=0,
    train_set=True,
    world_size=1,
    rank=0,
    seed=42,
    pin_memory=True,
):
    tokenizer = tiktoken.get_encoding("gpt2")

    dataset = load_dataset(dataset_name, streaming=True)
    split = dataset["train"] if train_set else dataset["validation"]

    if train_set:
        split = split.shuffle(seed=seed, buffer_size=10_000)

    streaming_dataset = IterableGPTDataset(
        dataset=split, tokenizer=tokenizer, max_length=max_length, stride=stride, rank=rank, world_size=world_size
    )
    return DataLoader(
        streaming_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=train_set,
    )



def create_dataloaderv1(
    txt,
    max_length=256,
    stride=256,
    batch_size=4,
    shuffle=True,
    drop_last=True,
    num_workers=0,
):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
    return dataloader


def calc_loss_batch(input, target, model, device):
    input = input.to(device)
    target = target.to(device)
    output = model(input)
    loss = torch.nn.functional.cross_entropy(output.flatten(0, 1), target.flatten())
    return loss


def calc_loss_dataloader(dataloader, model, device, num_batches=None):
    total_loss = 0.0
    batches_seen = 0

    for i, (input, target) in enumerate(dataloader):
        if num_batches is not None and i >= num_batches:
            break

        loss = calc_loss_batch(input, target, model, device)
        total_loss += loss.item()
        batches_seen += 1

    if batches_seen == 0:
        return float("nan")

    return total_loss / batches_seen


def _optimizer_step(
    model,
    optimizer,
    scaler,
    use_scaler: bool,
    max_grad_norm,
    global_step: int,
    warmup_steps: int,
    initial_warmup: float,
    peak_lr: float,
    lr_increment: float,
    track_lrs: list,
) -> int:
    global_step += 1
    if global_step < warmup_steps:
        lr = initial_warmup + (global_step * lr_increment)
    else:
        lr = peak_lr

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    track_lrs.append(lr)

    if use_scaler:
        if max_grad_norm is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

    optimizer.zero_grad(set_to_none=True)
    return global_step


def should_checkpoint(step, freq, is_main, save_path):
    return bool(freq > 0 and step > 0 and step % freq == 0 and is_main and save_path)


def train_llm(
    model,
    train_dataloader,
    val_dataloader,
    optimizer,
    num_epoch,
    device,
    start_context,
    tokenizer,
    eval_iter=20,
    eval_freq=100,
    warmup_steps=0,
    initial_warmup=0.0,
    peak_lr=0.001,
    grad_accum_steps=1,
    max_grad_norm=1.0,
    save_path=None,
    mlflow_experiment_name=None,
    amp=False,
    amp_dtype=torch.float16,
    world_size=1,
    rank=0,
    hf_repo=None,
    checkpoint_freq=1000,
    resume=False,
):
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps musi być >= 1")


    is_main = rank == 0
    raw_model = model.module if isinstance(model, DDP) else model

    uploader = CheckpointUploader(hf_repo, token=os.environ.get("HF_TOKEN")) if hf_repo is not None and is_main else None

    use_amp = amp and device.type in ("cuda", "cpu")
    use_scaler = use_amp and device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    track_train_loss, track_val_loss, track_tokens_seen, track_lrs = [], [], [], []
    tokens_seen = 0
    global_step = -1
    lr_increment = (peak_lr - initial_warmup) / warmup_steps if warmup_steps > 0 else 0.0
    start_epoch = 0

    if resume and hf_repo is not None:
        state = load_checkpoint(
            hf_repo, raw_model, optimizer, scaler, device,
            token=os.environ.get("HF_TOKEN"),
        )
        if state is not None:
            global_step = state["global_step"]
            start_epoch = state["epoch"]
            tokens_seen = state["tokens_seen"]
            logger.info(
                "Resumed from checkpoint: step=%d, epoch=%d, tokens_seen=%d",
                global_step, start_epoch, tokens_seen,
            )
        else:
            logger.info("No checkpoint found in %s, starting from scratch", hf_repo)
    epoch = start_epoch  # Initialize epoch variable to avoid UnboundLocalError in the finally block
    try:
        if is_main and mlflow_experiment_name:
            mlflow.set_experiment(mlflow_experiment_name)
            mlflow.start_run()
            mlflow.log_params(
                {
                    "num_epoch": num_epoch,
                    "eval_iter": eval_iter,
                    "warmup_steps": warmup_steps,
                    "initial_warmup": initial_warmup,
                    "peak_lr": peak_lr,
                    "grad_accum_steps": grad_accum_steps,
                    "max_grad_norm": max_grad_norm,
                    "amp": amp,
                    "amp_dtype": str(amp_dtype) if use_amp else "float32",
                    "world_size": world_size,
                }
            )

        for epoch in range(start_epoch, num_epoch):
            progress_bar = tqdm(
                train_dataloader,
                desc=f"Epoch {epoch+1}/{num_epoch}",
                unit="batch",
                leave=False,
                disable=not is_main,
            )
            model.train()
            optimizer.zero_grad(set_to_none=True)
            accum_counter = 0
            with logging_redirect_tqdm():
                for input_ids, target_ids in progress_bar:
                    accum_counter += 1
                    tokens_seen += input_ids.numel() * world_size

                    is_sync_step = (accum_counter % grad_accum_steps == 0)
                    sync_context = (
                        model.no_sync()
                        if (isinstance(model, DDP) and not is_sync_step)
                        else nullcontext()
                    )

                    with sync_context:
                        with torch.amp.autocast(
                            device_type=device.type, dtype=amp_dtype, enabled=use_amp
                        ):
                            loss = calc_loss_batch(input_ids, target_ids, model, device)
                            scaled_loss = loss / grad_accum_steps

                        if use_scaler:
                            scaler.scale(scaled_loss).backward()
                        else:
                            scaled_loss.backward()

                    if is_sync_step:
                        global_step = _optimizer_step(
                            model=model,
                            optimizer=optimizer,
                            scaler=scaler,
                            use_scaler=use_scaler,
                            max_grad_norm=max_grad_norm,
                            global_step=global_step,
                            warmup_steps=warmup_steps,
                            initial_warmup=initial_warmup,
                            peak_lr=peak_lr,
                            lr_increment=lr_increment,
                            track_lrs=track_lrs,
                        )

                        if global_step % eval_freq == 0:
                            train_loss, val_loss = eval_model(
                                train_dataloader, val_dataloader, model, device, eval_iter
                            )

                            if is_main:
                                lr = track_lrs[-1]
                                if mlflow_experiment_name:
                                    mlflow.log_metrics(
                                        {
                                            "train_loss": train_loss,
                                            "val_loss": val_loss,
                                            "tokens_seen": tokens_seen,
                                            "train_perplexity": torch.exp(
                                                torch.tensor(train_loss)
                                            ).item(),
                                            "val_perplexity": torch.exp(
                                                torch.tensor(val_loss)
                                            ).item(),
                                            "lr": lr,
                                        },
                                        step=global_step,
                                    )
                                track_train_loss.append(train_loss)
                                track_val_loss.append(val_loss)
                                track_tokens_seen.append(tokens_seen)

                                logger.info(f"Epoch: {epoch+1}, step: {global_step:06d}, lr: {lr}")
                                logger.info(f"Train loss: {train_loss:.3f}, Valid loss: {val_loss:.3f}")
                                logger.info(
                                    f"Training perplexity: {torch.exp(torch.tensor(train_loss)):.3f}, "
                                    f"Valid perplexity: {torch.exp(torch.tensor(val_loss)):.3f}"
                                )

                        if should_checkpoint(global_step, checkpoint_freq, is_main, save_path):
                            if uploader is not None:
                                safe_call(
                                    "checkpoint upload",
                                    uploader.save,
                                    raw_model, optimizer, scaler, global_step, epoch, save_path, tokens_seen,
                                    push=True,
                                )
                            else:
                                os.makedirs(save_path, exist_ok=True)
                                torch.save(raw_model.state_dict(), os.path.join(save_path, "checkpoint.pt"))
            if accum_counter % grad_accum_steps != 0:
                logger.warning(
                    "Dropping incomplete accumulation: %d batches", accum_counter % grad_accum_steps
                )
                optimizer.zero_grad(set_to_none=True)

            if is_main:
                generate_and_print_sample(raw_model, tokenizer, start_context, device)
    finally:
        if is_main:
            if mlflow_experiment_name:
                safe_call("mlflow.end_run", mlflow.end_run)

            # global_step == -1 oznacza, że nie zrobiono ani jednego kroku optymalizatora
            if save_path and global_step >= 0:
                if uploader is not None:
                    safe_call(
                        "final checkpoint",
                        uploader.save,
                        raw_model, optimizer, scaler, global_step, epoch, save_path, tokens_seen,
                        push=True,
                    )
                    safe_call("upload wait", uploader.wait)
                else:
                    os.makedirs(save_path, exist_ok=True)
                    safe_call(
                        "save weights",
                        torch.save,
                        raw_model.state_dict(),
                        os.path.join(save_path, "model.pt"),
                    )

    return track_train_loss, track_val_loss, track_tokens_seen, track_lrs


def eval_model(train_dataloader, val_dataloader, model, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_dataloader(
            train_dataloader, model, device, num_batches=eval_iter
        )
        val_loss = calc_loss_dataloader(
            val_dataloader, model, device, num_batches=eval_iter
        )
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, start_context, device):
    model.eval()
    context_length = model.pos_emb.weight.shape[0]
    input_tokens = text_to_tokens_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        output = generate_simple_text(model, input_tokens, 50, context_length)
    decoded_output = tokens_ids_to_text(output, tokenizer)
    logger.info(decoded_output.replace("\n", " "))
    model.train()
