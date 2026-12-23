"""
Fine-tune a trained DAN checkpoint (e.g. the merged model trained by train_dan_common_grad_acc)
on the dataset(s) of the given common config.

The vocabulary of the checkpoint is always used: it is written to vocab/<config.vocab_name>{w2i,i2w}.npy
in the current (experiment) directory, so that the datamodule here and test_dan_common.py run from the
same directory use the token indices the model was trained with.

Validation/test tokens missing from the checkpoint vocabulary are appended to its end. Only the dictionaries
are extended, not the model (out_categories stays the same), so the model can never predict these tokens and
they count as errors in the metrics. The training data must not contain such tokens.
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


def save_vocabulary(w2i, i2w, vocab_name):
    os.makedirs("vocab", exist_ok=True)
    np.save(f"vocab/{vocab_name}w2i.npy", w2i)
    np.save(f"vocab/{vocab_name}i2w.npy", i2w)


def write_checkpoint_vocabulary(w2i, i2w, vocab_name):
    """Stores the checkpoint vocabulary under the name the datamodule loads it from
    (see check_and_retrieveVocabulary). An existing vocabulary must contain the checkpoint vocabulary
    with the same indices (it can have extra tokens appended by a previous run)."""
    w2i_path = f"vocab/{vocab_name}w2i.npy"
    if not os.path.isfile(w2i_path):
        save_vocabulary(w2i, i2w, vocab_name)
    elif not w2i.items() <= np.load(w2i_path, allow_pickle=True).item().items():
        raise ValueError(f"Vocabulary {w2i_path} already exists and differs from the checkpoint vocabulary, "
                         "run the fine-tuning in a clean experiment directory")


def collect_tokens(datasets):
    tokens = set()
    for ds in datasets:
        for sequence in ds.get_gt():
            tokens.update(sequence)
    return tokens


def extend_vocabulary(model, datamodule):
    """Appends validation/test tokens missing from the checkpoint vocabulary to its end and sets the
    dictionaries of the model and of the datasets. Returns the extended (w2i, i2w).

    The new indices are >= out_categories, which is fine for validation/test (the ground truth is only
    decoded with i2w), but they are not valid as decoder inputs or loss targets. The training set therefore
    keeps only the tokens known to the model (teacher forcing also samples random tokens from its whole w2i)."""
    w2i, i2w = dict(model.hparams.w2i), dict(model.hparams.i2w)
    # The checkpoint vocabulary can already be extended if the checkpoint comes from a previous fine-tuning
    train_w2i = {token: idx for token, idx in w2i.items() if idx < model.hparams.out_categories}
    train_i2w = {idx: token for token, idx in train_w2i.items()}

    missing_train = collect_tokens(datamodule.train_sets) - train_w2i.keys()
    if missing_train:
        raise ValueError(f"{len(missing_train)} token(s) of the training data cannot be predicted by the "
                         f"checkpoint model: {sorted(missing_train)[:20]}")

    missing = sorted(collect_tokens(datamodule.val_sets + datamodule.test_sets) - w2i.keys())
    if missing:
        print(f"WARNING: {len(missing)} validation/test token(s) are not in the checkpoint vocabulary, added to its "
              f"end (the model cannot predict them): {missing}")
    for idx, token in enumerate(missing, start=max(i2w) + 1):
        w2i[token] = idx
        i2w[idx] = token

    # hparams are stored in the fine-tuned checkpoint, so it is loaded with the extended vocabulary
    model.hparams.w2i, model.hparams.i2w = w2i, i2w
    model.model.w2i, model.model.i2w = w2i, i2w
    model.model.config.w2i, model.model.config.i2w = w2i, i2w

    datamodule.train_set.set_dictionaries(train_w2i, train_i2w)
    datamodule.val_set.set_dictionaries(w2i, i2w)
    datamodule.test_set.set_dictionaries(w2i, i2w)
    return w2i, i2w


def main(config_path, checkpoint_path, lr=1e-5, gradient_accumulation=16, patience=5, min_delta=0.1,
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
    write_checkpoint_vocabulary(model.hparams.w2i, model.hparams.i2w, config.vocab_name)

    datamodule = AMNLTDatasetMergedDownsampling(config, seed=seed)
    w2i, i2w = extend_vocabulary(model, datamodule)
    # test_dan_common.py loads the vocabulary from this file
    save_vocabulary(w2i, i2w, config.vocab_name)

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
