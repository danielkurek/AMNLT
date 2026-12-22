"""
Fine-tune a trained DAN checkpoint (e.g. the merged model trained by train_dan_common_grad_acc)
on the dataset(s) of the given common config.

The vocabulary of the checkpoint is always used: it is written to vocab/<config.vocab_name>{w2i,i2w}.npy
in the current (experiment) directory, so that the datamodule here and test_dan_common.py run from the
same directory use the token indices the model was trained with.
"""
import os
import json
import types

import fire
import numpy as np
import random
import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger, TensorBoardLogger
from lightning.pytorch.callbacks.early_stopping import EarlyStopping

from AMNLT.scripts.smt_dan.dan_trainer import DAN_Trainer
from src.smt_dan.data_amnlt_merged import AMNLTDatasetMergedDownsampling
from src.ExperimentCommonConfig import experiment_config_from_dict

# Seed
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# Deterministic behavior
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

torch.set_float32_matmul_precision('high')


def write_checkpoint_vocabulary(w2i, i2w, vocab_name, vocab_dir="vocab"):
    """Stores the checkpoint vocabulary under the name the datamodule loads it from
    (see check_and_retrieveVocabulary). An existing vocabulary must be identical."""
    os.makedirs(vocab_dir, exist_ok=True)
    w2i_path = os.path.join(vocab_dir, f"{vocab_name}w2i.npy")
    i2w_path = os.path.join(vocab_dir, f"{vocab_name}i2w.npy")
    if os.path.isfile(w2i_path) or os.path.isfile(i2w_path):
        existing_w2i = np.load(w2i_path, allow_pickle=True).item()
        existing_i2w = np.load(i2w_path, allow_pickle=True).item()
        if existing_w2i != w2i or existing_i2w != i2w:
            raise ValueError(f"Vocabulary {w2i_path} already exists and differs from the checkpoint vocabulary, "
                             "run the fine-tuning in a clean experiment directory")
    else:
        np.save(w2i_path, w2i)
        np.save(i2w_path, i2w)


def check_tokens_in_vocabulary(datamodule, w2i):
    datasets = datamodule.train_sets + datamodule.val_sets + datamodule.test_sets
    tokens = set()
    for ds in datasets:
        for sequences in ds.get_gt():
            tokens.update(sequences)
    missing = tokens - set(w2i.keys())
    if missing:
        raise ValueError(f"{len(missing)} token(s) of the fine-tuning data are not in the checkpoint vocabulary: "
                         f"{sorted(missing)[:20]}")


def main(config_path, checkpoint_path, lr=1e-5, gradient_accumulation=16, patience=10, min_delta=0.1,
         val_every_n_epochs=1, max_epochs=10000, validate_before=True, threads=2, seed=42):
    """
    config_path: common config with the dataset(s) to fine-tune on
    checkpoint_path: pretrained DAN checkpoint (.ckpt)
    lr: constant Adam learning rate (pretraining used 1e-4)
    precision, limit_*_batches: passed to the Lightning Trainer (only for smoke tests, e.g. on CPU use --precision 32)
    """
    if threads is not None and threads > 0:
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
        if torch.get_num_interop_threads() != threads:
            torch.set_num_interop_threads(threads)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint path {checkpoint_path} does not exist")

    with open(config_path, "r") as f:
        config = experiment_config_from_dict(json.load(f))

    model = DAN_Trainer.load_from_checkpoint(checkpoint_path, weights_only=False)

    # Fine-tuning learning rate (the checkpoint class stays DAN_Trainer)
    def configure_optimizers_finetune(self):
        return torch.optim.Adam(list(self.model.encoder.parameters()) + list(self.model.decoder.parameters()),
                                lr=lr, amsgrad=False)
    model.configure_optimizers = types.MethodType(configure_optimizers_finetune, model)

    # The datamodule must use the vocabulary of the checkpoint
    w2i, i2w = model.hparams.w2i, model.hparams.i2w
    write_checkpoint_vocabulary(w2i, i2w, config.vocab_name)

    datamodule = AMNLTDatasetMergedDownsampling(config, seed=seed)
    if datamodule.train_set.w2i != w2i:
        raise RuntimeError("Datamodule did not load the checkpoint vocabulary")
    check_tokens_in_vocabulary(datamodule, w2i)

    finetune_name = f"{config.name}_finetune"
    experiment_name = f"DAN_{finetune_name}"
    loggers = [
        TensorBoardLogger(
            save_dir="logs/",
            name=experiment_name
        ),
        WandbLogger(
            project='DAN_AMNLT',
            group=config.name,
            name=experiment_name,
            log_model=False)
    ]

    checkpointer = ModelCheckpoint(dirpath=f"weights/{finetune_name}/", filename=f"{finetune_name}_DAN",
                                   monitor="val_CER", mode='min',
                                   save_top_k=1, verbose=True)
    early_stopper = EarlyStopping(
            monitor="val_CER",
            min_delta=min_delta,
            patience=patience,
            verbose=True,
            mode="min",
            strict=True,
            check_finite=True,
            check_on_train_epoch_end=False,
        )

    trainer = Trainer(max_epochs=max_epochs,
                      check_val_every_n_epoch=val_every_n_epochs,
                      logger=loggers, callbacks=[checkpointer, early_stopper],
                      precision="16-mixed",
                      accumulate_grad_batches=gradient_accumulation)

    if validate_before:
        # val_CER of the pretrained model on this dataset (baseline for the fine-tuning)
        print("Validation of the pretrained model before fine-tuning:")
        trainer.validate(model, datamodule=datamodule)

    trainer.fit(model, datamodule=datamodule)

    model = DAN_Trainer.load_from_checkpoint(checkpointer.best_model_path, weights_only=False)

    trainer.test(model, datamodule=datamodule)


if __name__ == "__main__":
    fire.Fire(main)
