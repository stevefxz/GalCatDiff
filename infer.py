import argparse
import torch
import copy
import numpy as np
import os
from glob import glob
from pathlib import Path
from models import EMA, GaussianDiffusion, Unet
from PIL import Image

def npz_to_npy(output_dir):
    # Find all directories for each class
    class_dirs = glob(os.path.join(output_dir, 'generate_npz', 'class_*'))
    for class_dir in class_dirs:
        class_name = os.path.basename(class_dir)
        # Process all .npz files in each class directory
        npz_files = glob(os.path.join(class_dir, '*.npz'))
        for npz_file in npz_files:
            data = np.load(npz_file)
            batch_number = os.path.basename(npz_file).split('.')[0].split('_')[-1]  # Extract batch number from filename
            for i, img in enumerate(data['arr_0']):
                npy_dir = os.path.join(output_dir, 'generate_npy', class_name)
                os.makedirs(npy_dir, exist_ok=True)
                npy_path = os.path.join(npy_dir, f"{class_name}_batch_{batch_number}_img_{i:04d}.npy")
                img = img.transpose(1, 2, 0)  # Adjust channel order
                np.save(npy_path, img)

def npy_to_png(output_dir):
    class_dirs = glob(os.path.join(output_dir, 'generate_npy', 'class_*'))
    for class_dir in class_dirs:
        npy_files = glob(os.path.join(class_dir, '*.npy'))
        for npy_file in npy_files:
            img = np.load(npy_file)
            img = (img*255).astype(np.uint8)
            image = Image.fromarray(img)
            class_name = os.path.basename(class_dir)
            png_dir = os.path.join(output_dir, 'generate_png', class_name)
            os.makedirs(png_dir, exist_ok=True)
            png_path = os.path.join(png_dir, os.path.basename(npy_file).replace('.npy', '.png'))
            image.save(png_path)

class Infer:
    def __init__(
        self,
        model,
        ema_decay,
        image_size,
        batch_size,
        rank,
        num_classes,
        save_dir,
        model_dir,
    ):
        super().__init__()

        self.model = torch.nn.DataParallel(model, device_ids=rank)
        self.ema = EMA(ema_decay)
        self.ema_model = copy.deepcopy(self.model)

        self.batch_size = batch_size
        self.image_size = image_size
        self.num_classes = num_classes

        self.save_dir = Path(save_dir)
        self.model_dir = Path(model_dir)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def load(self):
        print("Loading the model...")
        data = torch.load(self.model_dir)
        self.model.load_state_dict(data["model"])
        self.ema_model.load_state_dict(data["ema"])
        print("Model loaded.")

    def generate_and_save_images_qsample(
        self,
        images_per_class,
        cond_scale=6,
        rescaled_phi=0.75,
    ):
        self.load()

        for class_id in range(self.num_classes):

            num_images = images_per_class.get(class_id, 0)

            num_batches = num_images // self.batch_size
            remainder = num_images % self.batch_size

            class_folder = self.save_dir / f"class_{class_id}"
            class_folder.mkdir(exist_ok=True)

            for batch_num in range(num_batches):
                self.generate_batch(
                    class_id,
                    class_folder,
                    batch_size=self.batch_size,
                    batch_index=batch_num,
                    cond_scale=cond_scale,
                    rescaled_phi=rescaled_phi,
                )

            if remainder > 0:
                self.generate_batch(
                    class_id,
                    class_folder,
                    batch_size=remainder,
                    batch_index=num_batches,
                    cond_scale=cond_scale,
                    rescaled_phi=rescaled_phi,
                )

            print(
                f"Generated images for class {class_id} "
                f"saved to {class_folder}"
            )

    def generate_batch(
        self,
        class_id,
        class_folder,
        batch_size,
        batch_index,
        cond_scale,
        rescaled_phi,
    ):
        if batch_size is None:
            batch_size = self.batch_size

        class_tensor = torch.full(
            (batch_size,),
            class_id,
            dtype=torch.long,
        ).to(self.device)

        class_images = self.ema_model.module.sample(
            class_tensor,
            cond_scale=cond_scale,
            rescaled_phi=rescaled_phi,
        )

        class_images_np = class_images.cpu().numpy()

        npz_filename = (
            class_folder / f"infer_class_{class_id}_batch_{batch_index}.npz"
        )

        np.savez_compressed(npz_filename, class_images_np)

        print(f"Saved {npz_filename}")

def _parse_rank(rank_str):
    # examples: "0" or "0,1,2"
    return [int(x.strip()) for x in rank_str.split(",") if x.strip() != ""]


def _parse_images_per_class(spec):
    """
    example: "0:10,1:10,2:10,3:10,4:10,5:10"
    returns dict[int,int]
    """
    out = {}
    if spec is None:
        return out
    spec = spec.strip()
    if spec == "":
        return out
    parts = [p.strip() for p in spec.split(",") if p.strip() != ""]
    for p in parts:
        if ":" not in p:
            raise ValueError(f"Invalid token '{p}'. Expected 'k:v'. Example: 0:10,1:10")
        k_str, v_str = p.split(":", 1)
        out[int(k_str)] = int(v_str)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--num_classes", type=int, default=6)
    parser.add_argument("--cond_scale", type=float, default=1.0)
    parser.add_argument("--rescaled_phi", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--rank", type=str, default="0")
    parser.add_argument("--outdir", type=str, default="./output")
    parser.add_argument("--model_dir", type=str, default="./model.pt")

    # Unet / diffusion config 
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--dim_mults", type=str, default="1,2,4")
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--cond_drop_prob", type=float, default=0.1)
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--timesteps", type=int, default=1000)

    # images_per_class as CLI string
    parser.add_argument(
        "--images_per_class",
        type=str,
        default="0:10,1:10,2:10,3:10,4:10,5:10",
        help="class:numbers, e.g. '0:10,1:10,2:10,3:10,4:10,5:10'"
    )

    args = parser.parse_args()

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_classes = args.num_classes
    cond_scale = args.cond_scale
    rescaled_phi = args.rescaled_phi

    outdir = args.outdir
    save_dir = os.path.join(outdir, "generate_npz")
    os.makedirs(save_dir, exist_ok=True)

    dim_mults = tuple(int(x.strip()) for x in args.dim_mults.split(",") if x.strip() != "")

    model = Unet(
        dim=args.dim,
        num_classes=num_classes,
        dim_mults=dim_mults,
        channels=args.channels,
        cond_drop_prob=args.cond_drop_prob
    ).to(DEVICE)

    diffusion = GaussianDiffusion(
        model,
        image_size=args.image_size,
        timesteps=args.timesteps
    ).to(DEVICE)

    infer = Infer(
        diffusion,
        batch_size=args.batch_size,
        ema_decay=0.995,
        image_size=args.image_size,
        num_classes=num_classes,
        rank=_parse_rank(args.rank),
        save_dir=save_dir,
        model_dir=args.model_dir,
    )

    images_per_class = _parse_images_per_class(args.images_per_class)
    infer.generate_and_save_images_qsample(images_per_class, cond_scale, rescaled_phi)

    npz_to_npy(outdir)
    npy_to_png(outdir)