import os
os.environ.setdefault("WANDB_MODE", "offline")
import hydra
from omegaconf import OmegaConf
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor


from mango.models.module import PretrainingModule
from mango.datasets.PretrainDataset import create_dataloader
from mango.models.robot_encoder import build_fk_encoder
from hydra.core.hydra_config import HydraConfig


@hydra.main(version_base="1.2", config_path="configs", config_name="pretrain")
def main(cfg):
    print(OmegaConf.to_yaml(cfg))

    hydra_cfg = HydraConfig.get()
    config_name = hydra_cfg.job.config_name

    pl.seed_everything(cfg.seed)

    logger = WandbLogger(
        name=config_name,
        save_dir=f"{cfg.wandb.save_dir}/{config_name}",
        project=cfg.wandb.project
    )

    checkpoint_dir = os.path.join(cfg.training.save_dir, config_name, "checkpoints")

    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best-{epoch:02d}-{val_loss:.6f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
        verbose=True,
    )

    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    trainer = pl.Trainer(
        logger=logger,
        accelerator='gpu',
        devices=cfg.gpu,
        log_every_n_steps=cfg.log_every_n_steps,
        max_epochs=cfg.training.max_epochs,
        callbacks=[checkpoint_callback, lr_monitor],
    )


    train_loader = create_dataloader(
        cfg.dataset,
        return_weights=cfg.training.contact_map_weighted,
        split="train",
        split_seed=cfg.seed,
        robot_keypoint_num=cfg.training.robot_keypoint_num
    )

    val_loader = create_dataloader(
        cfg.dataset,
        return_weights=cfg.training.contact_map_weighted,
        split="val",
        split_seed=cfg.seed,
        robot_keypoint_num=cfg.training.robot_keypoint_num
    )

    fkNet = build_fk_encoder(cfg)

    model = PretrainingModule(
        cfg=cfg.training,
        encoder=fkNet,
        experiment_name=config_name,
    )

    resume_path = os.path.join(checkpoint_dir, "last.ckpt") if cfg.load_from_checkpoint else None
    trainer.fit(model, train_loader, val_loader, ckpt_path=resume_path)

    print(f"Best checkpoint path: {checkpoint_callback.best_model_path}")
    print(f"Best val_loss: {checkpoint_callback.best_model_score}")


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    torch.cuda.empty_cache()
    torch.multiprocessing.set_sharing_strategy("file_system")
    main()
