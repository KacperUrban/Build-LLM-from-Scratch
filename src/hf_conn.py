import os, torch
from huggingface_hub import HfApi, hf_hub_download

class CheckpointUploader:
    def __init__(self, repo_id, token=None):
        self.api = HfApi(token=token)
        self.repo_id = repo_id
        self.future = None
        self.api.create_repo(repo_id, private=True, exist_ok=True)

    def wait(self):
        fut, self.future = self.future, None
        if fut is not None:
            fut.result()

    def save(self, raw_model, optimizer, scaler, global_step, epoch,
             save_dir, tokens_seen, push=True):
        os.makedirs(save_dir, exist_ok=True)
        self.wait()  # poprzedni upload musi się skończyć przed nadpisaniem pliku

        final = os.path.join(save_dir, "checkpoint.pt")
        tmp = final + ".tmp"
        torch.save(
            {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "global_step": global_step,
                "epoch": epoch,
                "tokens_seen": tokens_seen,
            },
            tmp,
        )
        os.replace(tmp, final)  # atomowo

        if push:
            self.future = self.api.upload_file(
                path_or_fileobj=final,
                path_in_repo="checkpoint.pt",
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=f"step {global_step}",
                run_as_future=True,
            )

def load_checkpoint(repo_id, raw_model, optimizer, scaler, device, token=None):
    path = hf_hub_download(repo_id, "checkpoint.pt", token=token)
    ckpt = torch.load(path, map_location=device)
    raw_model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])
    return ckpt["global_step"], ckpt["epoch"], ckpt["tokens_seen"]