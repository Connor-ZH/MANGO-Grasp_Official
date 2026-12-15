import os
import torch
import pytorch_lightning as pl


from mango.utils.pretrain_utils import dist2weight, infonce_loss, mean_order


def contact_weighted_l1(prediction, target, weights):
    """Apply each hand's prior along the keypoint axis, shared across Gaussians."""
    if prediction.ndim != 3 or prediction.shape != target.shape or weights.shape != prediction.shape[:2]:
        raise ValueError(f"Expected fields [B,N,G] and weights [B,N], got "
                         f"{prediction.shape}, {target.shape}, {weights.shape}")
    return ((prediction - target).abs() * weights.unsqueeze(-1)).mean()


class _BaseTrainingModule(pl.LightningModule):
    """Shared optimization and raw checkpoint export for both training stages."""

    def __init__(self, cfg, experiment_name):
        super().__init__()
        self.cfg = cfg
        self.experiment_name = experiment_name
        os.makedirs(cfg.save_dir, exist_ok=True)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.cfg.lr)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            min_lr=1e-12
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
                "monitor": self.scheduler_monitor,
                "strict": True,
            },
        }

    def _save_weights(self, model):
        if self.global_rank != 0:
            return
        epoch = self.current_epoch + 1
        print(f"Training epoch: {epoch}")
        if epoch % self.cfg.save_every_n_epoch == 0:
            directory = os.path.join(self.cfg.save_dir, self.experiment_name)
            os.makedirs(directory, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(directory, f"epoch_{epoch}.pth"))


class TrainingModule(_BaseTrainingModule):
    scheduler_monitor = "train_loss"

    def __init__(self, cfg, network, experiment_name):
        super().__init__(cfg, experiment_name)
        self.network = network
        if not cfg.contact_map_weighted:
            raise ValueError("Training requires contact-weighted Mahalanobis fields")

    def training_step(self, batch, batch_idx):
        out = self.network(
            batch["robot_pc_initial"],
            batch["gaussian_center"], batch["gaussian_rot"],
            batch["gaussian_scale"], batch["gaussian_normal"],
            target_pc=batch["robot_pc_target"],
        )
        mu, logvar = out["mu"], out["logvar"]
        kl = -0.5 * torch.sum(1 + logvar - mu ** 2 - logvar.exp())
        loss_kl = (torch.sqrt(1 + kl ** 2) - 1) * self.cfg.loss_kl_weight
        prediction = torch.log1p(out["dist"])
        target = torch.log1p(batch["rho_gt"])
        loss_r = contact_weighted_l1(prediction, target, batch["weights"]) * self.cfg.loss_r_weight
        loss = loss_kl + loss_r
        self.log("train/loss_kl", loss_kl, prog_bar=True)
        self.log("train/loss_r", loss_r, prog_bar=True)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True,
                 sync_dist=True, batch_size=prediction.shape[0])
        return loss

    def on_train_epoch_end(self):
        self._save_weights(self.network)


class PretrainingModule(_BaseTrainingModule):
    scheduler_monitor = "val_loss"

    def __init__(self, cfg, encoder, experiment_name):
        super().__init__(cfg, experiment_name)
        self.encoder = encoder
        if not cfg.contact_map_weighted:
            raise ValueError("Pretraining requires keypoint contact weights")

    def _compute_losses(self, batch):
        robot_pc_1 = batch['robot_pc_1']
        robot_pc_2 = batch['robot_pc_2']
        q_1 = batch['q_1_joint']
        q_2 = batch['q_2_joint']

        desc_1, pred_2 = self.encoder(robot_pc_1, q_2)
        desc_2, pred_1 = self.encoder(robot_pc_2, q_1)

        weights_geo = dist2weight(robot_pc_1, func=lambda x: torch.tanh(10 * x))
        loss_ctr, similarity = infonce_loss(
            desc_1, desc_2,
            weights=weights_geo,
            temperature=self.cfg.temperature
        )

        weights_contact = batch['weights']

        squared_error_1 = (pred_1 - robot_pc_1) ** 2
        weighted_error_1 = weights_contact.unsqueeze(-1) * squared_error_1
        loss_fk_1 = weighted_error_1.mean()

        squared_error_2 = (pred_2 - robot_pc_2) ** 2
        weighted_error_2 = weights_contact.unsqueeze(-1) * squared_error_2
        loss_fk_2 = weighted_error_2.mean()

        loss_fk = 0.5 * (loss_fk_1 + loss_fk_2)
        loss = self.cfg.lambda_ctr * loss_ctr + self.cfg.lambda_fk * loss_fk
        mean_order_error = mean_order(similarity)

        return loss, loss_ctr, loss_fk, mean_order_error

    def _step(self, batch, mode):
        loss, ctr, fk, order = self._compute_losses(batch)
        self.log(f"{mode}_mean_order", order, on_step=False, on_epoch=True)
        self.log(f"{mode}_loss_ctr", ctr, prog_bar=False, on_step=False, on_epoch=True)
        self.log(f"{mode}_loss_fk", fk, prog_bar=False, on_step=False, on_epoch=True)
        self.log(f"{mode}_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def on_train_epoch_end(self):
        self._save_weights(self.encoder)
