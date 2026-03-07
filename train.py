import argparse
import copy
import logging
import os
from pathlib import Path
from time import time

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from torch.optim import Adam

from models import Unet, GaussianDiffusion, EMA


def cycle(dl):
    while True:
        for data in dl:
            yield data


class Trainer:
    def __init__(
        self,
        model,
        folder,
        ema_decay=0.995,
        image_size=256,
        train_batch_size=32,
        train_lr=2e-5,
        train_num_steps=50000,
        gradient_accumulate_every=1,
        step_start_ema=2000,
        update_ema_every=10,
        rank=[0, 1, 2],
        save_every=5000,
        num_workers=8,
        num_classes=7,
        sample_every=5000,
        logdir="./logs_unetarch124_acmix",
    ):
        super().__init__()
        self.model = torch.nn.DataParallel(model, device_ids=rank)
        self.ema = EMA(ema_decay)
        self.ema_model = copy.deepcopy(self.model)
        self.update_ema_every = update_ema_every

        self.step_start_ema = step_start_ema
        self.save_every = save_every
        self.sample_every = sample_every

        self.batch_size = train_batch_size
        self.image_size = image_size
        self.gradient_accumulate_every = gradient_accumulate_every
        self.train_num_steps = train_num_steps
        self.num_classes = num_classes

        self.logdir = Path(logdir)
        self.logdir.mkdir(exist_ok=True)

        self.setup_logging()
        param_count = self.count_parameters(self.model)
        self.log_parameters(param_count)

        self.dataset = datasets.ImageFolder(
            root=folder,
            transform=transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Lambda(lambda x: x * 2 - 1),
                ]
            ),
        )
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=train_batch_size,
            shuffle=True,
            num_workers=num_workers,
        )
        self.dataloader = cycle(self.dataloader)

        # keep your logic: optimizer uses the original `model` object passed into Trainer
        self.opt = Adam(model.parameters(), lr=train_lr)
        self.step = 0
        self.reset_parameters()

    def reset_parameters(self):
        self.ema_model.load_state_dict(self.model.state_dict())

    def step_ema(self):
        if self.step < self.step_start_ema:
            self.reset_parameters()
            return
        self.ema.update_model_average(self.ema_model, self.model)

    def save(self, milestone):
        data = {
            "step": self.step,
            "model": self.model.state_dict(),
            "ema": self.ema_model.state_dict(),
        }
        torch.save(data, str(self.logdir / f"{milestone:08d}-model.pt"))

    def count_parameters(self, model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    def setup_logging(self):
        log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        logging.basicConfig(
            filename=self.logdir / "training.log",
            level=logging.INFO,
            format=log_format,
        )

    def log_parameters(self, parameter_count):
        logging.info(f"Total trainable parameters: {parameter_count}")

    def load(self):
        print("load the model")
        model_filename = "./model.pt"
        data = torch.load(str(self.logdir / model_filename))

        self.step = data["step"]
        self.model.load_state_dict(data["model"])
        self.ema_model.load_state_dict(data["ema"])

    def sample_images(self, epoch):
        all_class_images = []

        for class_id in range(self.num_classes):
            class_tensor = torch.full((self.num_classes,), class_id, dtype=torch.long).to(
                device=DEVICE
            )
            class_images = self.ema_model.module.sample(class_tensor, cond_scale=6, rescaled_phi=0)
            all_class_images.append(class_images)

        all_images = torch.cat(all_class_images, dim=0)
        save_image(
            all_images,
            os.path.join(self.logdir, f"sample_{epoch}.png"),
            nrow=self.num_classes,
            normalize=True,
        )

    def train(self):
        t1 = time()
        total_loss = 0.0
        previous_loss = 0.0
        while self.step < self.train_num_steps:
            for i in range(self.gradient_accumulate_every):
                images, labels = next(self.dataloader)
                images, labels = images.to(device=DEVICE), labels.to(device=DEVICE)
                loss = self.model(images, classes=labels)
                total_loss += loss.item()
                (loss / self.gradient_accumulate_every).backward()

            loss_change = total_loss - previous_loss
            t0 = time()
            delta_t = t0 - t1
            print(
                f"{self.step}: Total Loss: {total_loss}, Loss Change: {loss_change}, delta_t: {delta_t:.03f}"
            )

            with open(str(self.logdir / "loss.txt"), "a") as df:
                df.write(f"{self.step},{total_loss},{loss_change},{delta_t:.03f}\n")

            previous_loss = total_loss
            total_loss = 0.0

            self.opt.step()
            self.opt.zero_grad()

            if self.step % self.update_ema_every == 0:
                self.step_ema()

            if self.step % self.sample_every == 0:
                self.sample_images(self.step)

            if self.step % self.save_every == 0:
                self.save(self.step)

            self.step += 1
            t1 = time()

        print("training completed")


def parse_args():
    p = argparse.ArgumentParser("Train diffusion model (all Trainer args exposed)")

    # Core data / path args
    p.add_argument(
    "--folder",
    type=str,
    required=True,
    help="Path to training dataset (ImageFolder root, with class subdirectories)",
    )

    # Device / DP args
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    p.add_argument(
        "--rank",
        type=str,
        default="0",
        help='DataParallel device_ids, e.g. "0" or "0,1,2"',
    )

    # Unet args
    p.add_argument("--unet-dim", type=int, default=64)
    p.add_argument("--channels", type=int, default=3)
    p.add_argument("--num-classes", type=int, default=6)
    p.add_argument("--dim-mults", type=str, default="1,2,4", help='e.g. "1,2,4"')
    p.add_argument("--cond-drop-prob", type=float, default=0.1)

    # Diffusion args
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--sampling-timesteps", type=int, default=None)
    p.add_argument(
        "--objective",
        type=str,
        default="pred_noise",
        choices=["pred_noise", "pred_x0", "pred_v"],
    )
    p.add_argument("--beta-schedule", type=str, default="cosine", choices=["linear", "cosine"])
    p.add_argument("--ddim-sampling-eta", type=float, default=1.0)
    p.add_argument("--offset-noise-strength", type=float, default=0.0)
    p.add_argument("--min-snr-loss-weight", action="store_true", default=False)
    p.add_argument("--min-snr-gamma", type=float, default=5.0)

    # Trainer args
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--train-batch-size", type=int, default=32)
    p.add_argument("--train-lr", type=float, default=1e-4)
    p.add_argument("--train-num-steps", type=int, default=100001)
    p.add_argument("--gradient-accumulate-every", type=int, default=1)
    p.add_argument("--step-start-ema", type=int, default=2000)
    p.add_argument("--update-ema-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--sample-every", type=int, default=10000)
    p.add_argument("--logdir", type=str, default="./logs")

    return p.parse_args()


def main():
    args = parse_args()

    global DEVICE
    if args.device == "cuda" and torch.cuda.is_available():
        DEVICE = torch.device("cuda")
    else:
        DEVICE = torch.device("cpu")

    # parse rank and dim_mults
    rank = [int(x) for x in args.rank.split(",") if x.strip() != ""]
    dim_mults = tuple(int(x) for x in args.dim_mults.split(",") if x.strip() != "")

    # build model (same overall wiring: Unet -> GaussianDiffusion -> Trainer)
    model = Unet(
        dim=args.unet_dim,
        num_classes=args.num_classes,
        dim_mults=dim_mults,
        channels=args.channels,
        cond_drop_prob=args.cond_drop_prob,
    ).to(DEVICE)

    diffusion = GaussianDiffusion(
        model,
        image_size=args.image_size,
        timesteps=args.timesteps,
        sampling_timesteps=args.sampling_timesteps,
        objective=args.objective,
        beta_schedule=args.beta_schedule,
        ddim_sampling_eta=args.ddim_sampling_eta,
        offset_noise_strength=args.offset_noise_strength,
        min_snr_loss_weight=args.min_snr_loss_weight,
        min_snr_gamma=args.min_snr_gamma,
    ).to(DEVICE)

    trainer = Trainer(
        diffusion,
        args.folder,
        ema_decay=args.ema_decay,
        image_size=args.image_size,
        train_batch_size=args.train_batch_size,
        train_lr=args.train_lr,
        train_num_steps=args.train_num_steps,
        gradient_accumulate_every=args.gradient_accumulate_every,
        step_start_ema=args.step_start_ema,
        update_ema_every=args.update_ema_every,
        rank=rank,
        save_every=args.save_every,
        num_workers=args.num_workers,
        num_classes=args.num_classes,
        sample_every=args.sample_every,
        logdir=args.logdir,
    )

    trainer.train()


if __name__ == "__main__":
    main()