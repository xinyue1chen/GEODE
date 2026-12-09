import argparse, os, sys, datetime, glob, importlib, csv, inspect, json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import time
import torch
import torchvision
import pytorch_lightning as pl
import copy
from tqdm import tqdm

from packaging import version
from omegaconf import OmegaConf
from torch.utils.data import random_split, DataLoader, Dataset, Subset
from functools import partial
from PIL import Image

from pytorch_lightning import seed_everything
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, LearningRateMonitor
try:
    from pytorch_lightning.utilities.rank_zero import rank_zero_only, rank_zero_info
except Exception:
    from pytorch_lightning.utilities.distributed import rank_zero_only
    from pytorch_lightning.utilities import rank_zero_info

from ldm.data.base import Txt2ImgIterableBaseDataset
from ldm.util import instantiate_from_config

MULTINODE_HACKS = False

@rank_zero_only
def rank_zero_print(*args):
    print(*args)

def modify_weights(w, scale = 1e-6, n=2):
    """Modify weights to accomodate concatenation to unet"""
    extra_w = scale*torch.randn_like(w)
    new_w = w.clone()
    for i in range(n):
        new_w = torch.cat((new_w, extra_w.clone()), dim=1)
    return new_w


def get_parser(**parser_kwargs):
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ("yes", "true", "t", "y", "1"):
            return True
        elif v.lower() in ("no", "false", "f", "n", "0"):
            return False
        else:
            raise argparse.ArgumentTypeError("Boolean value expected.")

    parser = argparse.ArgumentParser(**parser_kwargs)
    parser.add_argument(
        "--finetune_from",
        type=str,
        nargs="?",
        default="",
        help="path to checkpoint to load model state from"
    )
    parser.add_argument(
        "-n",
        "--name",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="postfix for logdir",
    )
    parser.add_argument(
        "-r",
        "--resume",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="resume from logdir or checkpoint in logdir",
    )
    parser.add_argument(
        "-b",
        "--base",
        nargs="*",
        metavar="base_config.yaml",
        help="paths to base configs. Loaded from left-to-right. "
             "Parameters can be overwritten or added with command-line options of the form `--key value`.",
        default=list(),
    )
    parser.add_argument(
        "-t",
        "--train",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="train",
    )
    parser.add_argument(
        "--no-test",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="disable test",
    )
    parser.add_argument(
        "-p",
        "--project",
        help="name of new or path to existing project"
    )
    parser.add_argument(
        "-d",
        "--debug",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="enable post-mortem debugging",
    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=23,
        help="seed for seed_everything",
    )
    parser.add_argument(
        "-f",
        "--postfix",
        type=str,
        default="",
        help="post-postfix for default name",
    )
    parser.add_argument(
        "-l",
        "--logdir",
        type=str,
        default="logs",
        help="directory for logging dat shit",
    )
    parser.add_argument(
        "--scale_lr",
        type=str2bool,
        nargs="?",
        const=True,
        default=True,
        help="scale base-lr by ngpu * batch_size * n_accumulate",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help="resolution of image",
    )
    parser.add_argument(
        "--LoRA",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="enable LoRA fine-tuning path",
    )
    parser.add_argument(
        "--devices",
        type=str,
        default="",
        help="Lightning devices, e.g. '4' or '0,1,2,3'.",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="",
        help="Legacy Lightning GPU list; converted to devices.",
    )
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=-1,
        help="Override trainer max_epochs. -1 means keep yaml.",
    )
    parser.add_argument(
        "--num_nodes",
        type=int,
        default=None,
        help="Override trainer num_nodes.",
    )
    parser.add_argument(
        "--check_val_every_n_epoch",
        type=int,
        default=None,
        help="Override trainer check_val_every_n_epoch.",
    )
    return parser


def nondefault_trainer_args(opt):
    # Legacy helper kept for compatibility; trainer args are handled explicitly below.
    return []


class WrappedDataset(Dataset):
    """Wraps an arbitrary object with __len__ and __getitem__ into a pytorch dataset"""

    def __init__(self, dataset):
        self.data = dataset

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def worker_init_fn(_):
    worker_info = torch.utils.data.get_worker_info()

    dataset = worker_info.dataset
    worker_id = worker_info.id

    if isinstance(dataset, Txt2ImgIterableBaseDataset):
        split_size = dataset.num_records // worker_info.num_workers
        # reset num_records to the true number to retain reliable length information
        dataset.sample_ids = dataset.valid_ids[worker_id * split_size:(worker_id + 1) * split_size]
        current_id = np.random.choice(len(np.random.get_state()[1]), 1)
        return np.random.seed(np.random.get_state()[1][current_id] + worker_id)
    else:
        return np.random.seed(np.random.get_state()[1][0] + worker_id)


class DataModuleFromConfig(pl.LightningDataModule):
    def __init__(self, batch_size, train=None, validation=None, test=None, predict=None,
                 wrap=False, num_workers=None, shuffle_test_loader=False, use_worker_init_fn=False,
                 shuffle_val_dataloader=False, num_val_workers=None):
        super().__init__()
        self.batch_size = batch_size
        self.dataset_configs = dict()
        self.num_workers = num_workers if num_workers is not None else batch_size * 2
        if num_val_workers is None:
            self.num_val_workers = self.num_workers
        else:
            self.num_val_workers = num_val_workers
        self.use_worker_init_fn = use_worker_init_fn
        if train is not None:
            self.dataset_configs["train"] = train
            self.train_dataloader = self._train_dataloader
        if validation is not None:
            self.dataset_configs["validation"] = validation
            self.val_dataloader = partial(self._val_dataloader, shuffle=shuffle_val_dataloader)
        if test is not None:
            self.dataset_configs["test"] = test
            self.test_dataloader = partial(self._test_dataloader, shuffle=shuffle_test_loader)
        if predict is not None:
            self.dataset_configs["predict"] = predict
            self.predict_dataloader = self._predict_dataloader
        self.wrap = wrap

    def prepare_data(self):
        for data_cfg in self.dataset_configs.values():
            instantiate_from_config(data_cfg)

    def setup(self, stage=None):
        self.datasets = dict(
            (k, instantiate_from_config(self.dataset_configs[k]))
            for k in self.dataset_configs)
        if self.wrap:
            for k in self.datasets:
                self.datasets[k] = WrappedDataset(self.datasets[k])

    def _train_dataloader(self):
        is_iterable_dataset = isinstance(self.datasets['train'], Txt2ImgIterableBaseDataset)
        if is_iterable_dataset or self.use_worker_init_fn:
            init_fn = worker_init_fn
        else:
            init_fn = None
        return DataLoader(self.datasets["train"], batch_size=self.batch_size, drop_last = True,
                          num_workers=self.num_workers, shuffle=False if is_iterable_dataset else True,
                          worker_init_fn=init_fn)

    def _val_dataloader(self, shuffle=False):
        if isinstance(self.datasets['validation'], Txt2ImgIterableBaseDataset) or self.use_worker_init_fn:
            init_fn = worker_init_fn
        else:
            init_fn = None
        return DataLoader(self.datasets["validation"],
                          batch_size=self.batch_size,
                          num_workers=self.num_val_workers,
                          worker_init_fn=init_fn,
                          shuffle=shuffle)

    def _test_dataloader(self, shuffle=False):
        is_iterable_dataset = isinstance(self.datasets['train'], Txt2ImgIterableBaseDataset)
        if is_iterable_dataset or self.use_worker_init_fn:
            init_fn = worker_init_fn
        else:
            init_fn = None

        # do not shuffle dataloader for iterable dataset
        shuffle = shuffle and (not is_iterable_dataset)

        return DataLoader(self.datasets["test"], batch_size=self.batch_size,
                          num_workers=self.num_workers, worker_init_fn=init_fn, shuffle=shuffle)

    def _predict_dataloader(self, shuffle=False):
        if isinstance(self.datasets['predict'], Txt2ImgIterableBaseDataset) or self.use_worker_init_fn:
            init_fn = worker_init_fn
        else:
            init_fn = None
        return DataLoader(self.datasets["predict"], batch_size=self.batch_size,
                          num_workers=self.num_workers, worker_init_fn=init_fn)


class SetupCallback(Callback):
    def __init__(self, resume, now, logdir, ckptdir, cfgdir, config,
                 lightning_config, debug):
        super().__init__()
        self.resume = resume
        self.now = now
        self.logdir = logdir
        self.ckptdir = ckptdir
        self.cfgdir = cfgdir
        self.config = config
        self.lightning_config = lightning_config
        self.debug = debug

    def on_keyboard_interrupt(self, trainer, pl_module):
        if not self.debug:
            rank_zero_print("Summoning checkpoint.")
            ckpt_path = os.path.join(self.ckptdir, "last.ckpt")
            trainer.save_checkpoint(ckpt_path)

    def on_fit_start(self, trainer, pl_module):
        if trainer.global_rank == 0:
            # Create logdirs and save configs
            os.makedirs(self.logdir, exist_ok=True)
            os.makedirs(self.ckptdir, exist_ok=True)
            os.makedirs(self.cfgdir, exist_ok=True)

            if "callbacks" in self.lightning_config:
                if 'metrics_over_trainsteps_checkpoint' in self.lightning_config['callbacks']:
                    os.makedirs(os.path.join(self.ckptdir, 'trainstep_checkpoints'), exist_ok=True)
            rank_zero_print("Project config")
            rank_zero_print(OmegaConf.to_yaml(self.config))
            if MULTINODE_HACKS:
                import time
                time.sleep(5)
            OmegaConf.save(self.config,
                           os.path.join(self.cfgdir, "{}-project.yaml".format(self.now)))

            rank_zero_print("Lightning config")
            rank_zero_print(OmegaConf.to_yaml(self.lightning_config))
            OmegaConf.save(OmegaConf.create({"lightning": self.lightning_config}),
                           os.path.join(self.cfgdir, "{}-lightning.yaml".format(self.now)))

        else:
            # In DDP all ranks share the same logdir; renaming it here would race
            # against rank 0's makedirs+save and cause FileNotFoundError.
            pass


class EpochSummaryLogger(Callback):
    """Print one summary line per epoch for train and val metrics."""

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.global_rank != 0:
            return
        metrics = {k: v for k, v in trainer.callback_metrics.items()
                   if k.startswith("train/")}
        parts = [f"epoch={trainer.current_epoch}"]
        parts += [f"{k}={v:.4f}" for k, v in sorted(metrics.items())]
        rank_zero_print("[train] " + "  ".join(parts))

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.global_rank != 0:
            return
        metrics = {k: v for k, v in trainer.callback_metrics.items()
                   if k.startswith("val/")}
        parts = [f"epoch={trainer.current_epoch}"]
        parts += [f"{k}={v:.4f}" for k, v in sorted(metrics.items())]
        rank_zero_print("[ val ] " + "  ".join(parts))


class ImageLogger(Callback):
    def __init__(self, batch_frequency, max_images, clamp=True, increase_log_steps=True,
                 rescale=True, disabled=False, log_on_batch_idx=False, log_first_step=False,
                 log_images_kwargs=None, log_all_val=False):
        super().__init__()
        self.rescale = rescale
        self.batch_freq = batch_frequency
        self.max_images = max_images
        self.logger_log_images = {}
        if hasattr(pl.loggers, "TestTubeLogger"):
            self.logger_log_images[pl.loggers.TestTubeLogger] = self._testtube
        if hasattr(pl.loggers, "TensorBoardLogger"):
            self.logger_log_images[pl.loggers.TensorBoardLogger] = self._testtube
        self.log_steps = [2 ** n for n in range(int(np.log2(self.batch_freq)) + 1)]
        if not increase_log_steps:
            self.log_steps = [self.batch_freq]
        self.clamp = clamp
        self.disabled = disabled
        self.log_on_batch_idx = log_on_batch_idx
        self.log_images_kwargs = log_images_kwargs if log_images_kwargs else {}
        self.log_first_step = log_first_step
        self.log_all_val = log_all_val

    @rank_zero_only
    def _testtube(self, pl_module, images, batch_idx, split):
        for k in images:
            grid = torchvision.utils.make_grid(images[k])
            grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w

            tag = f"{split}/{k}"
            pl_module.logger.experiment.add_image(
                tag, grid,
                global_step=pl_module.global_step)


    @rank_zero_only
    def log_local(self, save_dir, split, images,
                  global_step, current_epoch, batch_idx):

        root = os.path.join(save_dir, "images", split)
        os.makedirs(root, exist_ok=True)

        subroot_name = "gs-{:06}_e-{:06}_b-{:06}".format(
                global_step,
                current_epoch,
                batch_idx)
        subroot = os.path.join(root, subroot_name)
        os.makedirs(subroot, exist_ok=True)

        # save images individually
        for k in images:
            k_path = os.path.join(subroot, k)
            os.makedirs(k_path, exist_ok=True)
            base_count = len(glob.glob(os.path.join(k_path, "*.png")))
            for img in images[k]:
                if self.rescale:
                    img = (img + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
                img = img.transpose(0, 1).transpose(1, 2).squeeze(-1)
                img = img.numpy()
                img = (img * 255).astype(np.uint8)
                filename = "{}_gs-{:06}_e-{:06}_b-{:06}_{:08}.png".format(
                    k,
                    global_step,
                    current_epoch,
                    batch_idx,
                    base_count)
                path = os.path.join(k_path, filename)
                Image.fromarray(img).save(path)
                base_count += 1

        gt_target_wholes = images["inputs"]
        conditioning_occlusions = images["conditioning"]
        scale1_preds = images["samples"]
        scale3_preds = images["samples_cfg_scale_3.00"]

        visualization_dir = os.path.join(subroot, "visualizations")
        os.makedirs(visualization_dir, exist_ok=True)
        fullgrid_images = list()
        for i in range(len(conditioning_occlusions)):
            target_image = gt_target_wholes[i]
            conditioning_image = conditioning_occlusions[i]
            scale1_pred = scale1_preds[i]
            scale3_pred = scale3_preds[i]

            fullgrid_images.extend([conditioning_image, target_image, scale1_pred, scale3_pred])

            # current sample plot
            grid = torchvision.utils.make_grid([conditioning_image, target_image, scale1_pred, scale3_pred])
            if self.rescale:
                grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
            grid = grid.transpose(0, 1).transpose(1, 2).squeeze(-1)
            grid = grid.numpy()
            grid = (grid * 255).astype(np.uint8)

            filename = "{}_gs-{:06}_e-{:06}_b-{:06}.png".format(
                i,
                global_step,
                current_epoch,
                batch_idx)
            path = os.path.join(visualization_dir, filename)
            Image.fromarray(grid).save(path)

        half1_images = fullgrid_images[:len(fullgrid_images)//2]
        half2_images = fullgrid_images[len(fullgrid_images)//2:]

        grid = torchvision.utils.make_grid(half1_images, nrow=4)
        if self.rescale:
            grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
        grid = grid.transpose(0, 1).transpose(1, 2).squeeze(-1)
        grid = grid.numpy()
        grid = (grid * 255).astype(np.uint8)

        fullgrid_filename = "all1_gs-{:06}_e-{:06}_b-{:06}.png".format(
                global_step,
                current_epoch,
                batch_idx)
        fullgrid_path = os.path.join(visualization_dir, fullgrid_filename)
        Image.fromarray(grid).save(fullgrid_path)

        grid = torchvision.utils.make_grid(half2_images, nrow=4)
        if self.rescale:
            grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
        grid = grid.transpose(0, 1).transpose(1, 2).squeeze(-1)
        grid = grid.numpy()
        grid = (grid * 255).astype(np.uint8)

        fullgrid_filename = "all2_gs-{:06}_e-{:06}_b-{:06}.png".format(
                global_step,
                current_epoch,
                batch_idx)
        fullgrid_path = os.path.join(visualization_dir, fullgrid_filename)
        Image.fromarray(grid).save(fullgrid_path)



    @rank_zero_only
    def log_local_grid(self, save_dir, split, images,
                  global_step, current_epoch, batch_idx):
        root = os.path.join(save_dir, "images", split)
        for k in images:
            grid = torchvision.utils.make_grid(images[k], nrow=4)
            if self.rescale:
                grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
            grid = grid.transpose(0, 1).transpose(1, 2).squeeze(-1)
            grid = grid.numpy()
            grid = (grid * 255).astype(np.uint8)

            filename = "{}_gs-{:06}_e-{:06}_b-{:06}.png".format(
                k,
                global_step,
                current_epoch,
                batch_idx)
            path = os.path.join(root, filename)
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            Image.fromarray(grid).save(path)


    def log_img(self, pl_module, batch, batch_idx, split="train"):
        check_idx = batch_idx if self.log_on_batch_idx else pl_module.global_step
        if self.log_all_val and split == "val":
            should_log = True
        else:
            should_log = self.check_frequency(check_idx)
        if (should_log and  (check_idx % self.batch_freq == 0) and
                hasattr(pl_module, "log_images") and
                callable(pl_module.log_images) and
                self.max_images > 0):
            logger = type(pl_module.logger)

            is_train = pl_module.training
            if is_train:
                pl_module.eval()

            with torch.no_grad():
                images = pl_module.log_images(batch, split=split, **self.log_images_kwargs)

            for k in images:
                N = min(images[k].shape[0], self.max_images)
                images[k] = images[k][:N]
                if isinstance(images[k], torch.Tensor):
                    images[k] = images[k].detach().cpu()
                    if self.clamp:
                        images[k] = torch.clamp(images[k], -1., 1.)

            self.log_local(pl_module.logger.save_dir, split, images,
                           pl_module.global_step, pl_module.current_epoch, batch_idx)

            logger_log_images = self.logger_log_images.get(logger, lambda *args, **kwargs: None)
            logger_log_images(pl_module, images, pl_module.global_step, split)

            if is_train:
                pl_module.train()

    def check_frequency(self, check_idx):
        if ((check_idx % self.batch_freq) == 0 or (check_idx in self.log_steps)) and (
                check_idx > 0 or self.log_first_step):
            try:
                self.log_steps.pop(0)
            except IndexError as e:
                rank_zero_print(e)
                pass
            return True
        return False

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=None):
        if not self.disabled and (pl_module.global_step > 0 or self.log_first_step):
            self.log_img(pl_module, batch, batch_idx, split="train")

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=None):
        if not self.disabled and pl_module.global_step > 0:
            self.log_img(pl_module, batch, batch_idx, split="val")
        if hasattr(pl_module, 'calibrate_grad_norm'):
            if (pl_module.calibrate_grad_norm and batch_idx % 25 == 0) and batch_idx > 0:
                self.log_gradients(trainer, pl_module, batch_idx=batch_idx)


class CUDACallback(Callback):
    # see https://github.com/SeanNaren/minGPT/blob/master/mingpt/callback.py
    def __init__(self):
        super().__init__()
        self.start_time = None

    def on_fit_start(self, trainer, pl_module):
        # When resuming from a mid-epoch checkpoint, Lightning can reach
        # on_train_epoch_end without having called on_train_epoch_start first.
        if self.start_time is None:
            self.start_time = time.time()

    def on_train_epoch_start(self, trainer, pl_module):
        if not torch.cuda.is_available():
            self.start_time = time.time()
            return
        root_device = getattr(getattr(trainer, "strategy", None), "root_device", torch.device("cuda", 0))
        if getattr(root_device, "type", None) == "cuda":
            torch.cuda.reset_peak_memory_stats(root_device)
            torch.cuda.synchronize(root_device)
        self.start_time = time.time()

    def on_train_epoch_end(self, trainer, pl_module, *args, **kwargs):
        if not torch.cuda.is_available():
            return
        root_device = getattr(getattr(trainer, "strategy", None), "root_device", torch.device("cuda", 0))
        if getattr(root_device, "type", None) != "cuda":
            return

        torch.cuda.synchronize(root_device)
        max_memory = torch.cuda.max_memory_allocated(root_device) / 2 ** 20
        if self.start_time is None:
            self.start_time = time.time()
        epoch_time = time.time() - self.start_time

        try:
            reduce_fn = getattr(getattr(trainer, "strategy", None), "reduce", None)
            if callable(reduce_fn):
                max_memory = reduce_fn(max_memory)
                epoch_time = reduce_fn(epoch_time)

            rank_zero_info(f"Average Epoch time: {epoch_time:.2f} seconds")
            rank_zero_info(f"Average Peak memory {max_memory:.2f}MiB")
        except AttributeError:
            pass


class BestEpochModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that writes best_epoch.json only after a checkpoint exists."""

    _FILENAME = "best_epoch.json"
    _TXT_FILENAME = "best_epoch.txt"

    @staticmethod
    def _to_float(value):
        if value is None:
            return None
        if torch.is_tensor(value):
            value = value.detach().cpu()
            if value.numel() != 1:
                return None
            value = value.item()
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _same_path(a, b):
        return bool(a and b) and os.path.abspath(str(a)) == os.path.abspath(str(b))

    def _write_best_epoch_files(self, trainer, filepath):
        if not trainer.is_global_zero:
            return
        monitor = getattr(self, "monitor", None)
        best_model_path = getattr(self, "best_model_path", None)
        if not monitor or not self._same_path(filepath, best_model_path):
            return

        best_score = self._to_float(getattr(self, "best_model_score", None))
        if best_score is None:
            best_score = self._to_float(trainer.callback_metrics.get(monitor))
        if best_score is None:
            return

        ckptdir = getattr(self, "dirpath", None) or os.path.dirname(filepath)
        os.makedirs(ckptdir, exist_ok=True)
        info_path = os.path.join(ckptdir, self._FILENAME)
        txt_path = os.path.join(ckptdir, self._TXT_FILENAME)
        epoch = int(trainer.current_epoch)
        ckpt_name = os.path.basename(filepath)

        with open(info_path, "w") as f:
            json.dump({
                "best_epoch": epoch,
                "best_score": best_score,
                "monitor": monitor,
                "best_ckpt_name": ckpt_name,
                "best_ckpt_path": filepath,
            }, f, indent=2)

        with open(txt_path, "w") as f:
            f.write("Best checkpoint\n")
            f.write(f"  epoch      : {epoch}\n")
            f.write(f"  {monitor:<20}: {best_score:.6f}\n")
            f.write(f"  checkpoint : {ckpt_name}\n")
            f.write(f"  path       : {filepath}\n")
            f.write(f"  updated_at : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        rank_zero_info(
            f"[BestEpochModelCheckpoint] Best checkpoint: epoch={epoch}, "
            f"{monitor}={best_score:.5f} -> {info_path}"
        )

    def _save_checkpoint(self, trainer, filepath):
        super()._save_checkpoint(trainer, filepath)
        self._write_best_epoch_files(trainer, filepath)


class BestEpochTracker(Callback):
    """Tracks the best validation epoch and the actual checkpoint path.

    Deprecated sidecar writer. Prefer BestEpochModelCheckpoint so best_epoch.json
    is written only after Lightning has actually saved the best checkpoint.
    """
    _FILENAME = "best_epoch.json"
    _TXT_FILENAME = "best_epoch.txt"

    def __init__(self, monitor, mode="min"):
        super().__init__()
        self.monitor = monitor
        self.mode = mode
        self._path = None
        self._txt_path = None
        self.best_score = None
        self.best_epoch = None

    def _ckptdir(self, trainer):
        ckpt_cb = self._checkpoint_callback(trainer)
        if ckpt_cb is not None and getattr(ckpt_cb, "dirpath", None):
            return ckpt_cb.dirpath
        return None

    def _checkpoint_callback(self, trainer):
        for cb in trainer.callbacks:
            if isinstance(cb, ModelCheckpoint) and getattr(cb, "dirpath", None):
                return cb
        return None

    def on_train_start(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        ckptdir = self._ckptdir(trainer)
        if ckptdir is None:
            return
        self._path = os.path.join(ckptdir, self._FILENAME)
        self._txt_path = os.path.join(ckptdir, self._TXT_FILENAME)
        if os.path.isfile(self._path):
            with open(self._path) as f:
                info = json.load(f)
            self.best_score = info.get("best_score")
            self.best_epoch = info.get("best_epoch")
            rank_zero_info(
                f"[BestEpochTracker] Loaded previous best: "
                f"epoch={self.best_epoch}, {self.monitor}={self.best_score:.5f}"
            )

    def on_validation_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        current = trainer.callback_metrics.get(self.monitor)
        if current is None:
            return
        current = float(current)
        epoch = trainer.current_epoch
        is_better = (
            self.best_score is None
            or (self.mode == "min" and current < self.best_score)
            or (self.mode == "max" and current > self.best_score)
        )
        if not is_better:
            return
        self.best_score = current
        self.best_epoch = epoch
        if self._path is None:
            ckptdir = self._ckptdir(trainer)
            if ckptdir:
                self._path = os.path.join(ckptdir, self._FILENAME)
                self._txt_path = os.path.join(ckptdir, self._TXT_FILENAME)

        ckpt_path = None
        ckpt_cb = self._checkpoint_callback(trainer)
        if ckpt_cb is not None:
            candidate = getattr(ckpt_cb, "best_model_path", None)
            candidate_score = getattr(ckpt_cb, "best_model_score", None)
            score_matches = False
            if candidate_score is not None:
                try:
                    score_matches = abs(float(candidate_score) - current) < 1e-8
                except (TypeError, ValueError):
                    score_matches = False
            epoch_matches = candidate and f"{epoch:06d}" in os.path.basename(candidate)
            if candidate and os.path.isfile(candidate) and (score_matches or epoch_matches):
                ckpt_path = candidate

        if ckpt_path is None:
            rank_zero_info(
                f"[BestEpochTracker] ModelCheckpoint has not exposed a saved "
                f"best checkpoint for epoch={epoch}; not writing best_epoch.json."
            )
            return

        ckpt_name = os.path.basename(ckpt_path) if ckpt_path else None
        if self._path:
            os.makedirs(os.path.dirname(self._path), exist_ok=True)
            with open(self._path, "w") as f:
                json.dump({
                    "best_epoch": epoch,
                    "best_score": current,
                    "monitor": self.monitor,
                    "best_ckpt_name": ckpt_name,
                    "best_ckpt_path": ckpt_path,
                }, f, indent=2)
        if self._txt_path:
            import datetime
            with open(self._txt_path, "w") as f:
                f.write(f"Best checkpoint\n")
                f.write(f"  epoch      : {epoch}\n")
                f.write(f"  {self.monitor:<20}: {current:.6f}\n")
                f.write(f"  checkpoint : {ckpt_name}\n")
                f.write(f"  path       : {ckpt_path}\n")
                f.write(f"  updated_at : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        rank_zero_info(
            f"[BestEpochTracker] New best: epoch={epoch}, "
            f"{self.monitor}={current:.5f} -> {self._path}"
        )


class SingleImageLogger(Callback):
    """does not save as grid but as single images"""
    def __init__(self, batch_frequency, max_images, clamp=True, increase_log_steps=True,
                 rescale=True, disabled=False, log_on_batch_idx=False, log_first_step=False,
                 log_images_kwargs=None, log_always=False):
        super().__init__()
        self.rescale = rescale
        self.batch_freq = batch_frequency
        self.max_images = max_images
        self.logger_log_images = {}
        if hasattr(pl.loggers, "TestTubeLogger"):
            self.logger_log_images[pl.loggers.TestTubeLogger] = self._testtube
        if hasattr(pl.loggers, "TensorBoardLogger"):
            self.logger_log_images[pl.loggers.TensorBoardLogger] = self._testtube
        self.log_steps = [2 ** n for n in range(int(np.log2(self.batch_freq)) + 1)]
        if not increase_log_steps:
            self.log_steps = [self.batch_freq]
        self.clamp = clamp
        self.disabled = disabled
        self.log_on_batch_idx = log_on_batch_idx
        self.log_images_kwargs = log_images_kwargs if log_images_kwargs else {}
        self.log_first_step = log_first_step
        self.log_always = log_always

    @rank_zero_only
    def _testtube(self, pl_module, images, batch_idx, split):
        for k in images:
            grid = torchvision.utils.make_grid(images[k])
            grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w

            tag = f"{split}/{k}"
            pl_module.logger.experiment.add_image(
                tag, grid,
                global_step=pl_module.global_step)

    @rank_zero_only
    def log_local(self, save_dir, split, images,
                  global_step, current_epoch, batch_idx):
        root = os.path.join(save_dir, "images", split)
        os.makedirs(root, exist_ok=True)
        for k in images:
            subroot = os.path.join(root, k)
            os.makedirs(subroot, exist_ok=True)
            base_count = len(glob.glob(os.path.join(subroot, "*.png")))
            for img in images[k]:
                if self.rescale:
                    img = (img + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
                img = img.transpose(0, 1).transpose(1, 2).squeeze(-1)
                img = img.numpy()
                img = (img * 255).astype(np.uint8)
                filename = "{}_gs-{:06}_e-{:06}_b-{:06}_{:08}.png".format(
                    k,
                    global_step,
                    current_epoch,
                    batch_idx,
                    base_count)
                path = os.path.join(subroot, filename)
                Image.fromarray(img).save(path)
                base_count += 1

    def log_img(self, pl_module, batch, batch_idx, split="train", save_dir=None):
        check_idx = batch_idx if self.log_on_batch_idx else pl_module.global_step
        if (self.check_frequency(check_idx) and  # batch_idx % self.batch_freq == 0
                hasattr(pl_module, "log_images") and
                callable(pl_module.log_images) and
                self.max_images > 0) or self.log_always:
            logger = type(pl_module.logger)

            is_train = pl_module.training
            if is_train:
                pl_module.eval()

            with torch.no_grad():
                images = pl_module.log_images(batch, split=split, **self.log_images_kwargs)

            for k in images:
                N = min(images[k].shape[0], self.max_images)
                images[k] = images[k][:N]
                if isinstance(images[k], torch.Tensor):
                    images[k] = images[k].detach().cpu()
                    if self.clamp:
                        images[k] = torch.clamp(images[k], -1., 1.)

            self.log_local(pl_module.logger.save_dir if save_dir is None else save_dir, split, images,
                           pl_module.global_step, pl_module.current_epoch, batch_idx)

            logger_log_images = self.logger_log_images.get(logger, lambda *args, **kwargs: None)
            logger_log_images(pl_module, images, pl_module.global_step, split)

            if is_train:
                pl_module.train()

    def check_frequency(self, check_idx):
        if ((check_idx % self.batch_freq) == 0 or (check_idx in self.log_steps)) and (
                check_idx > 0 or self.log_first_step):
            try:
                self.log_steps.pop(0)
            except IndexError as e:
                rank_zero_print(e)
            return True
        return False


if __name__ == "__main__":
    # custom parser to specify config files, train, test and debug mode,
    # postfix, resume.
    # `--key value` arguments are interpreted as arguments to the trainer.
    # `nested.key=value` arguments are interpreted as config parameters.
    # configs are merged from left-to-right followed by command line parameters.

    # model:
    #   base_learning_rate: float
    #   target: path to lightning module
    #   params:
    #       key: value
    # data:
    #   target: main.DataModuleFromConfig
    #   params:
    #      batch_size: int
    #      wrap: bool
    #      train:
    #          target: path to train dataset
    #          params:
    #              key: value
    #      validation:
    #          target: path to validation dataset
    #          params:
    #              key: value
    #      test:
    #          target: path to test dataset
    #          params:
    #              key: value
    # lightning: (optional, has sane defaults and can be specified on cmdline)
    #   trainer:
    #       additional arguments to trainer
    #   logger:
    #       logger to instantiate
    #   modelcheckpoint:
    #       modelcheckpoint to instantiate
    #   callbacks:
    #       callback1:
    #           target: importpath
    #           params:
    #               key: value

    now = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")

    # add cwd for convenience and to make classes in this file available when
    # running as `python main.py`
    # (in particular `main.DataModuleFromConfig`)
    sys.path.append(os.getcwd())

    parser = get_parser()

    opt, unknown = parser.parse_known_args()
    if opt.name and opt.resume:
        raise ValueError(
            "-n/--name and -r/--resume cannot be specified both."
            "If you want to resume training in a new log folder, "
            "use -n/--name in combination with --resume_from_checkpoint"
        )
    if opt.resume:
        if not os.path.exists(opt.resume):
            raise ValueError("Cannot find {}".format(opt.resume))
        if os.path.isfile(opt.resume):
            paths = opt.resume.split("/")
            # idx = len(paths)-paths[::-1].index("logs")+1
            # logdir = "/".join(paths[:idx])
            logdir = "/".join(paths[:-2])
            ckpt = opt.resume
        else:
            assert os.path.isdir(opt.resume), opt.resume
            logdir = opt.resume.rstrip("/")
            ckpt = os.path.join(logdir, "checkpoints", "last.ckpt")

        opt.resume_from_checkpoint = ckpt
        base_configs = sorted(glob.glob(os.path.join(logdir, "configs/*.yaml")))
        opt.base = base_configs + opt.base
        _tmp = logdir.split("/")
        nowname = _tmp[-1]
    else:
        if opt.name:
            name = "_" + opt.name
        elif opt.base:
            cfg_fname = os.path.split(opt.base[0])[-1]
            cfg_name = os.path.splitext(cfg_fname)[0]
            name = "_" + cfg_name
        else:
            name = ""
        nowname = now + name + opt.postfix
        logdir = os.path.join(opt.logdir, nowname)

    ckptdir = os.path.join(logdir, "checkpoints")
    cfgdir = os.path.join(logdir, "configs")
    seed_everything(opt.seed)

    try:
        # init and save configs
        configs = [OmegaConf.load(cfg) for cfg in opt.base]
        cli = OmegaConf.from_dotlist(unknown)
        config = OmegaConf.merge(*configs, cli)
        if opt.LoRA:
            if "model" in config and "params" in config.model:
                config.model.params["lora_enabled"] = True
                config.model.params.setdefault("lora_rank", 4)
                config.model.params.setdefault("lora_alpha", 4.0)
                config.model.params.setdefault("lora_dropout", 0.0)
                config.model.params["unet_trainable"] = "lora"
                rank_zero_print("CLI --LoRA True: enabling LoRA and setting unet_trainable='lora'")
            else:
                rank_zero_print("CLI --LoRA True: model config missing, LoRA not applied to config")
        lightning_config = config.pop("lightning", OmegaConf.create())
        # merge trainer cli with config (Lightning 2.x friendly)
        trainer_config = lightning_config.get("trainer", OmegaConf.create())

        if opt.max_epochs >= 0:
            trainer_config["max_epochs"] = opt.max_epochs
        if opt.num_nodes is not None:
            trainer_config["num_nodes"] = opt.num_nodes
        if opt.check_val_every_n_epoch is not None:
            trainer_config["check_val_every_n_epoch"] = opt.check_val_every_n_epoch

        cli_devices = opt.devices.strip() if isinstance(opt.devices, str) else ""
        cli_gpus = opt.gpus.strip() if isinstance(opt.gpus, str) else ""
        if cli_devices or cli_gpus:
            dev = cli_devices or cli_gpus
            trainer_config["devices"] = int(dev) if dev.isdigit() else dev
            trainer_config["accelerator"] = "gpu"

        if "gpus" in trainer_config:
            g = trainer_config.pop("gpus")
            if "devices" not in trainer_config:
                if isinstance(g, str):
                    g = g.strip()
                    trainer_config["devices"] = int(g) if g.isdigit() else g
                else:
                    trainer_config["devices"] = g
                trainer_config["accelerator"] = "gpu"

        cpu = str(trainer_config.get("accelerator", "")).lower() != "gpu"
        if not cpu:
            rank_zero_print(f"Running on devices={trainer_config.get('devices')}")

        trainer_opt = argparse.Namespace(**trainer_config)
        lightning_config.trainer = trainer_config

        # model
        model = instantiate_from_config(config.model)
        model.cpu()

        if not opt.finetune_from == "":
            rank_zero_print(f"Attempting to load state from {opt.finetune_from}")
            old_state = torch.load(opt.finetune_from, map_location="cpu", weights_only=False)

            if "state_dict" in old_state:
                rank_zero_print(f"Found nested key 'state_dict' in checkpoint, loading this instead")
                old_state = old_state["state_dict"]

            """
            Comment this block for ablation training, uncomment for regular fine-tuning.
            """
            # Expand the input conv when loading checkpoints trained with fewer concat channels.
            in_filters_load = old_state["model.diffusion_model.input_blocks.0.0.weight"]
            new_state = model.state_dict()
            in_filters_current = new_state["model.diffusion_model.input_blocks.0.0.weight"]
            in_shape = in_filters_current.shape
            if in_shape != in_filters_load.shape:
                input_keys = [
                    "model.diffusion_model.input_blocks.0.0.weight",
                    "model_ema.diffusion_modelinput_blocks00weight",
                ]

                for input_key in input_keys:
                    if input_key not in old_state or input_key not in new_state:
                        continue
                    input_weight = new_state[input_key]
                    if input_weight.size() != old_state[input_key].size():
                        print(f"Manual init: {input_key}")
                        input_weight.zero_()
                        keep_channels = min(input_weight.shape[1], old_state[input_key].shape[1])
                        input_weight[:, :keep_channels, :, :].copy_(old_state[input_key][:, :keep_channels, :, :])
                        old_state[input_key] = torch.nn.parameter.Parameter(input_weight)

            m, u = model.load_state_dict(old_state, strict=False)

            if len(m) > 0:
                rank_zero_print("missing keys:")
                rank_zero_print(m)
            if len(u) > 0:
                rank_zero_print("unexpected keys:")
                rank_zero_print(u)

        # trainer and callbacks
        trainer_kwargs = dict()

        # default logger configs
        default_logger_cfgs = {
            "wandb": {
                "target": "pytorch_lightning.loggers.WandbLogger",
                "params": {
                    "name": nowname,
                    "save_dir": logdir,
                    "offline": opt.debug,
                    "id": nowname,
                }
            },
            "tensorboard": {
                "target": "pytorch_lightning.loggers.TensorBoardLogger",
                "params": {
                    "name": "tensorboard",
                    "save_dir": logdir,
                }
            },
        }
        default_logger_cfg = default_logger_cfgs["tensorboard"]
        if "logger" in lightning_config:
            logger_cfg = lightning_config.logger
        else:
            logger_cfg = OmegaConf.create()
        logger_cfg = OmegaConf.merge(default_logger_cfg, logger_cfg)
        trainer_kwargs["logger"] = instantiate_from_config(logger_cfg)
        # print(trainer_kwargs["logger"])

        # modelcheckpoint - use TrainResult/EvalResult(checkpoint_on=metric) to
        # specify which metric is used to determine best models
        default_modelckpt_cfg = {
            "target": "main.BestEpochModelCheckpoint",
            "params": {
                "dirpath": ckptdir,
                "filename": "{epoch:06}",
                "verbose": True,
                "save_last": True,
            }
        }
        if hasattr(model, "monitor"):
            rank_zero_print(f"Monitoring {model.monitor} as best checkpoint metric.")

        if "modelcheckpoint" in lightning_config:
            modelckpt_cfg = lightning_config.modelcheckpoint
        else:
            modelckpt_cfg =  OmegaConf.create()
        modelckpt_cfg = OmegaConf.merge(default_modelckpt_cfg, modelckpt_cfg)
        modelckpt_params = modelckpt_cfg.get("params", {})
        monitor_metric = str(modelckpt_params.get("monitor", ""))
        if monitor_metric.startswith("val/"):
            # Validation metrics are only fresh after validation.  Saving on
            # train steps can compare stale val metrics and miss the true best
            # epoch, so normalize the primary checkpoint callback to validation
            # epoch saves.
            if "every_n_train_steps" in modelckpt_params:
                del modelckpt_params["every_n_train_steps"]
            if "train_time_interval" in modelckpt_params:
                del modelckpt_params["train_time_interval"]
            modelckpt_params["every_n_epochs"] = int(modelckpt_params.get("every_n_epochs", 1) or 1)
            modelckpt_params["save_on_train_epoch_end"] = False
        rank_zero_print(f"Merged modelckpt-cfg: \n{modelckpt_cfg}")
        if version.parse(pl.__version__) < version.parse('1.4.0'):
            trainer_kwargs["checkpoint_callback"] = instantiate_from_config(modelckpt_cfg)

        # add callback which sets up log directory
        default_callbacks_cfg = {
            "setup_callback": {
                "target": "main.SetupCallback",
                "params": {
                    "resume": opt.resume,
                    "now": now,
                    "logdir": logdir,
                    "ckptdir": ckptdir,
                    "cfgdir": cfgdir,
                    "config": config,
                    "lightning_config": lightning_config,
                    "debug": opt.debug,
                }
            },
            "image_logger": {
                "target": "main.ImageLogger",
                "params": {
                    "batch_frequency": 750,
                    "max_images": 4,
                    "clamp": True
                }
            },
            "learning_rate_logger": {
                "target": "main.LearningRateMonitor",
                "params": {
                    "logging_interval": "step",
                    # "log_momentum": True
                }
            },
            "cuda_callback": {
                "target": "main.CUDACallback"
            },
        }
        if version.parse(pl.__version__) >= version.parse('1.4.0'):
            default_callbacks_cfg.update({'checkpoint_callback': modelckpt_cfg})

        if "callbacks" in lightning_config:
            callbacks_cfg = lightning_config.callbacks
        else:
            callbacks_cfg = OmegaConf.create()

        if 'metrics_over_trainsteps_checkpoint' in callbacks_cfg:
            rank_zero_print(
                'Caution: Saving checkpoints every n train steps without deleting. This might require some free space.')
            default_metrics_over_trainsteps_ckpt_dict = {
                'metrics_over_trainsteps_checkpoint':
                    {"target": 'pytorch_lightning.callbacks.ModelCheckpoint',
                     'params': {
                         "dirpath": os.path.join(ckptdir, 'trainstep_checkpoints'),
                         "filename": "{epoch:06}-{step:09}",
                         "verbose": True,
                         'save_top_k': -1,
                         'every_n_train_steps': 50,
                         'save_weights_only': True
                     }
                     }
            }
            default_callbacks_cfg.update(default_metrics_over_trainsteps_ckpt_dict)

        callbacks_cfg = OmegaConf.merge(default_callbacks_cfg, callbacks_cfg)
        if 'ignore_keys_callback' in callbacks_cfg and hasattr(trainer_opt, 'resume_from_checkpoint'):
            callbacks_cfg.ignore_keys_callback.params['ckpt_path'] = trainer_opt.resume_from_checkpoint
        elif 'ignore_keys_callback' in callbacks_cfg:
            del callbacks_cfg['ignore_keys_callback']

        trainer_kwargs["callbacks"] = [instantiate_from_config(callbacks_cfg[k]) for k in callbacks_cfg]
        trainer_kwargs["callbacks"].append(EpochSummaryLogger())
        find_unused_cfg = lightning_config.get("find_unused_parameters", True)
        if isinstance(find_unused_cfg, str):
            find_unused = find_unused_cfg.strip().lower() in ("1", "true", "yes", "y", "on")
        else:
            find_unused = bool(find_unused_cfg)

        strategy_devices = trainer_config.get("devices", 1)
        if isinstance(strategy_devices, int):
            num_devices = strategy_devices
        elif isinstance(strategy_devices, str):
            dev = strategy_devices.strip()
            num_devices = int(dev) if dev.isdigit() else len([x for x in dev.split(",") if x.strip() != ""])
        elif isinstance(strategy_devices, (list, tuple)):
            num_devices = len(strategy_devices)
        else:
            num_devices = 1

        if (
            str(trainer_config.get("accelerator", "")).lower() == "gpu"
            and num_devices > 1
            and "strategy" not in trainer_config
        ):
            trainer_kwargs["strategy"] = (
                "ddp_find_unused_parameters_true" if find_unused else "ddp_find_unused_parameters_false"
            )
        if MULTINODE_HACKS:
            # disable resume from hpc ckpts
            # NOTE below only works in later versions
            # from pytorch_lightning.plugins.environments import SLURMEnvironment
            # trainer_kwargs["plugins"].append(SLURMEnvironment(auto_requeue=False))
            # hence we monkey patch things
            from pytorch_lightning.trainer.connectors.checkpoint_connector import CheckpointConnector
            setattr(CheckpointConnector, "hpc_resume_path", None)

        # PL registers its own SIGUSR1 handler inside trainer.fit() that overrides the user's
        # melk handler and tries scontrol requeue. On partitions where requeue is not permitted
        # this causes both DDP processes to exit with code 1 after the first epoch checkpoint
        # is saved. Disable auto-requeue so the user's melk handler remains active.
        try:
            from pytorch_lightning.plugins.environments import SLURMEnvironment
            slurm_plugin = SLURMEnvironment(auto_requeue=False)
            trainer_kwargs.setdefault("plugins", [])
            trainer_kwargs["plugins"].append(slurm_plugin)
        except Exception:
            pass

        if opt.resume and "resume_from_checkpoint" in inspect.signature(Trainer).parameters:
            trainer_config["resume_from_checkpoint"] = opt.resume_from_checkpoint

        trainer = Trainer(**dict(trainer_config), **trainer_kwargs)
        trainer.logdir = logdir  ###

        # data
        data = instantiate_from_config(config.data)
        # NOTE according to https://pytorch-lightning.readthedocs.io/en/latest/datamodules.html
        # calling these ourselves should not be necessary but it is.
        # lightning still takes care of proper multiprocessing though
        data.prepare_data()
        data.setup(stage="fit")
        rank_zero_print("#### Data ####")
        try:
            for k in data.datasets:
                rank_zero_print(f"{k}, {data.datasets[k].__class__.__name__}, {len(data.datasets[k])}")
        except:
            rank_zero_print("datasets not yet initialized.")

        # configure learning rate
        bs, base_lr = config.data.params.batch_size, config.model.base_learning_rate
        if not cpu:
            devices_cfg = lightning_config.trainer.get("devices", 1)
            if isinstance(devices_cfg, int):
                ngpu = devices_cfg
            elif isinstance(devices_cfg, str):
                ngpu = len([x for x in devices_cfg.split(",") if x.strip() != ""])
            elif isinstance(devices_cfg, (list, tuple)):
                ngpu = len(devices_cfg)
            else:
                ngpu = 1
        else:
            ngpu = 1
        if 'accumulate_grad_batches' in lightning_config.trainer:
            accumulate_grad_batches = lightning_config.trainer.accumulate_grad_batches
        else:
            accumulate_grad_batches = 1
        rank_zero_print(f"accumulate_grad_batches = {accumulate_grad_batches}")
        lightning_config.trainer.accumulate_grad_batches = accumulate_grad_batches
        if opt.scale_lr:
            model.learning_rate = accumulate_grad_batches * ngpu * bs * base_lr
            rank_zero_print(
                "Setting learning rate to {:.2e} = {} (accumulate_grad_batches) * {} (num_gpus) * {} (batchsize) * {:.2e} (base_lr)".format(
                    model.learning_rate, accumulate_grad_batches, ngpu, bs, base_lr))
        else:
            model.learning_rate = base_lr
            rank_zero_print("++++ NOT USING LR SCALING ++++")
            rank_zero_print(f"Setting learning rate to {model.learning_rate:.2e}")


        # allow checkpointing via USR1
        def melk(*args, **kwargs):
            # run all checkpoint hooks — all ranks must call save_checkpoint in DDP
            rank_zero_print("Summoning checkpoint.")
            ckpt_path = os.path.join(ckptdir, "last.ckpt")
            trainer.save_checkpoint(ckpt_path)


        def divein(*args, **kwargs):
            if trainer.global_rank == 0:
                import pudb;
                pudb.set_trace()


        import signal

        signal.signal(signal.SIGUSR1, melk)
        signal.signal(signal.SIGUSR2, divein)

        # run
        if opt.train:
            try:
                fit_kwargs = {}
                fit_params = inspect.signature(trainer.fit).parameters
                if opt.resume and "ckpt_path" in fit_params:
                    fit_kwargs["ckpt_path"] = opt.resume_from_checkpoint
                if opt.resume and "weights_only" in fit_params:
                    fit_kwargs["weights_only"] = False
                trainer.fit(model, data, **fit_kwargs)
            except Exception:
                if not opt.debug:
                    melk()
                raise
        if not opt.no_test and not trainer.interrupted:
            trainer.test(model, data)
    except Exception:
        if opt.debug and trainer.global_rank == 0:
            try:
                import pudb as debugger
            except ImportError:
                import pdb as debugger
            debugger.post_mortem()
        raise
    finally:
        # move newly created debug project to debug_runs
        if opt.debug and not opt.resume and trainer.global_rank == 0:
            dst, name = os.path.split(logdir)
            dst = os.path.join(dst, "debug_runs", name)
            os.makedirs(os.path.split(dst)[0], exist_ok=True)
            os.rename(logdir, dst)
        #if trainer.global_rank == 0:
        #    rank_zero_print(trainer.profiler.summary())
