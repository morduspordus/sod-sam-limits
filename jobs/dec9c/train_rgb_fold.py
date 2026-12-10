"""Samba (CVPR 2025) RGB training on one half of DUTS-TR, for out-of-fold maps (round-5 reviews).

Copied from Samba's train/train_rgb.py, which is unchanged except:
  * the training set is ./rgb_dataset/DUTS-TR-<fold>/train.txt (one half of DUTS-TR, made by make_folds.py);
  * no per-epoch evaluation and no checkpoint selection on DUTS-TE (the official script selects the epoch
    with the best S-measure on DUTS-TE, a test set): the checkpoints after --save-epochs are kept, and the
    job uses the last one;
  * seed, --epoch, the output folder and a timing print are arguments / additions.
Optimizer, learning rate, cosine schedule (T_max 10 epochs, stepped per epoch), batch 2 with 4-step gradient
accumulation, augmentations, input size 448 and the loss (BCE + IoU on both outputs) are the official ones.
Run from ~/samba/Samba with PYTHONPATH=$PWD:$PWD/dataset:$PWD/transform.
"""
import argparse
import datetime
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import transform_single
from rgb_dataset import Dataset
from torch.utils import data
from torchvision import transforms

import IOU
from models.SalMamba_single import Model
from utils.init_func import group_weight

p = {'lr': 1e-4, 'wd': 0.01}
CE = torch.nn.BCEWithLogitsLoss(reduction='mean')
IOU = IOU.IOU(size_average=True)


def structure_loss(pred, mask):
    return CE(pred, mask) + IOU(torch.sigmoid(pred), mask)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', required=True, choices=['A', 'B'])
    ap.add_argument('--epoch', type=int, default=50)
    ap.add_argument('--save-epochs', type=int, nargs='+', default=[30, 40, 50])
    ap.add_argument('--input_size', type=int, default=448)
    ap.add_argument('--batch_size', type=int, default=2)
    ap.add_argument('--num_thread', type=int, default=6)
    ap.add_argument('--seed', type=int, default=1024)
    ap.add_argument('--save_fold', default='./checkpoints/oof')
    ap.add_argument('--max-iters', type=int, default=0, help='smoke test: stop each epoch after this many batches')
    cfg = ap.parse_args()
    os.makedirs(cfg.save_fold, exist_ok=True)
    set_seed(cfg.seed)

    tr = transforms.Compose([
        transform_single.RandomFlip(),
        transform_single.RandomRotate(),
        transform_single.colorEnhance(),
        transform_single.randomPeper(),
        transform_single.FixedResize(size=(cfg.input_size, cfg.input_size)),
        transform_single.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        transform_single.ToTensor()])
    ds = Dataset(datasets=['DUTS-TR-' + cfg.fold], transform=tr, mode='train')
    loader = data.DataLoader(ds, batch_size=cfg.batch_size, num_workers=cfg.num_thread, drop_last=True, shuffle=True)
    print(f"fold {cfg.fold}: {len(ds)} training images, {len(loader)} batches per epoch", flush=True)

    model = Model().cuda()          # the VMamba-S backbone loads its ImageNet weights in its constructor
    params_list = group_weight([], model, nn.BatchNorm2d, p['lr'])
    optimizer = torch.optim.AdamW(params_list, lr=p['lr'], betas=(0.9, 0.999), weight_decay=p['wd'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-5, last_epoch=-1)
    accumulation_steps = 4
    t0 = time.time()
    for epoch in range(cfg.epoch):
        model.train()
        optimizer.zero_grad()
        loss_all, n = 0.0, 0
        for i, b in enumerate(loader):
            if cfg.max_iters and i >= cfg.max_iters:
                break
            image, label = b['image'], b['label']
            if image.size()[2:] != label.size()[2:]:
                print("Skip this batch")
                continue
            image, label = image.cuda(), label.cuda()
            out, saliency = model(image)
            loss = structure_loss(out, label) + structure_loss(saliency, label)
            loss.backward()
            if (i + 1) % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
            loss_all += loss.item()
            n += 1
            if epoch == 0 and i in (49, 499):
                print(f"  {i + 1} batches in {time.time() - t0:.0f}s", flush=True)
        scheduler.step()
        print(f"{datetime.datetime.now():%H:%M} epoch {epoch + 1}/{cfg.epoch} loss {loss_all / max(n, 1):.4f} "
              f"lr {optimizer.param_groups[0]['lr']:.2e} ({time.time() - t0:.0f}s)", flush=True)
        if epoch + 1 in cfg.save_epochs or epoch + 1 == cfg.epoch:
            torch.save(model.state_dict(), f"{cfg.save_fold}/samba_{cfg.fold}_ep{epoch + 1}.pth")
    print("FOLD_TRAIN_DONE", flush=True)


if __name__ == '__main__':
    main()
