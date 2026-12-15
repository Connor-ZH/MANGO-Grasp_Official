import os
os.environ.setdefault("WANDB_MODE", "offline")
import hydra
import torch
import pytorch_lightning as pl
from omegaconf import OmegaConf
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

from mango.datasets.CMapDataset import create_dataloader
from mango.models.network import create_network
from mango.models.module import TrainingModule
from hydra.core.hydra_config import HydraConfig


@hydra.main(version_base="1.2", config_path="configs", config_name="train")
def main(cfg):
    print(OmegaConf.to_yaml(cfg))
    hydra_cfg = HydraConfig.get()
    config_name = hydra_cfg.job.config_name
    pl.seed_everything(cfg.seed)

    robot_keypoint_num = cfg.training.gaussian_count
    use_rho = cfg.training.use_rho

    logger = WandbLogger(
        name=config_name,
        save_dir=f"{cfg.wandb.save_dir}/{config_name}",
        project=cfg.wandb.project
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=f"{cfg.training.save_dir}/{config_name}",
        save_top_k=0,
        save_last=True,
    )

    trainer = pl.Trainer(
        logger=logger,
        accelerator='gpu',
        strategy='ddp_find_unused_parameters_true' if (cfg.model.pretrain is not None) else 'auto',
        devices=cfg.gpu,
        max_epochs=cfg.training.max_epochs,
        log_every_n_steps=cfg.log_every_n_steps,
        gradient_clip_val=0.1,
        callbacks=[checkpoint_callback, LearningRateMonitor(logging_interval="epoch")]
    )

    train_dataloader = create_dataloader(cfg.dataset, mode="train",
                                         robot_keypoint_num=robot_keypoint_num,
                                         use_gaussian=cfg.training.use_gaussian,
                                         gaussian_count=cfg.training.gaussian_count,
                                         clamp_scale=cfg.training.clamp_scale,
                                         use_rho=use_rho)

    network = create_network(cfg, mode="train")

    model = TrainingModule(
        cfg=cfg.training,
        network=network,
        experiment_name=config_name,
    )

    resume_path = os.path.join(checkpoint_callback.dirpath, "last.ckpt") if cfg.load_from_checkpoint else None
    trainer.fit(model, train_dataloaders=train_dataloader,
                ckpt_path=resume_path)


if __name__ == "__main__":
    torch.cuda.empty_cache()
    torch.multiprocessing.set_sharing_strategy("file_system")
    main()
