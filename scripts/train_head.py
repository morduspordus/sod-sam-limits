"""Item 7: a small refinement head trained on DUTS-TR to fuse the SOD map and the SAM outputs.

Input (8 channels at 352x352): RGB (ImageNet-normalized), SOD map, SAM mask count / 3, the three SAM
mask probabilities. Output: a saliency map. Loss: BCE + IoU. Light U-Net (~2M parameters).
Selection: best epoch by F^max on MSOD + MSRA-B1K (the selection set used for the tuned models).
Ablations: --inputs keeps only some channel groups (rgb 3, sod 1, sam 4), e.g. "rgb sod" (no SAM).
Training sets: DUTS-TR (the SOD models' own training set, where their maps are unrealistically good)
and MSRA-B4K (4000 images unseen by them); the cluster job trains both and validation decides.
Then the maps of the seven datasets are written to <OUT_ROOT>/<sod_model>_head/<dataset>/sod/<id>.png,
so they evaluate like any other SOD model (fuse_eval --methods sod, or as the input of the graph cut).

  python scripts/train_head.py --sod-model samba --epochs 30
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Dec 22: live_embed imports scripts/sam_embed.py; under python -I the script's own folder is not on sys.path
sys.path.insert(1, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from sodsam import data, metrics, pipeline

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
GROUPS = {"rgb": [0, 1, 2], "sod": [3], "sam": [4, 5, 6, 7], "vote": [8]}     # channels of features()
# Jan 1 (CVIU review dec30b r01 M1: the learned frozen-SAM probe falls below the three-parameter vote): --vote-residual
# gives the head the vote's binary map (the paper's tuned vote, saved as <sod>/<ds>/gc_zoom by save_maps.py) as a
# ninth input channel and makes its output the vote plus a learned correction, logit = VOTE_SCALE (2 v - 1) + g f(x),
# with the gate g a scalar that starts at 0 (VoteResHead). At the start the head's map is the vote itself, and epoch -1
# (before training) competes in the epoch selection, so on the selection images it cannot end below the vote. At test
# time the correction f(x), computed at the head's 352 x 352, is resized and added to the vote's logit at full size.
# Off (default): the paper's head, unchanged.
VOTE_RES = False
VOTE_SUB = "gc_zoom"
VOTE_SCALE = 4.0


def channels(inputs):
    return sorted(c for g in inputs for c in GROUPS[g])


def add_vote(inp, sod_model, dataset, id_):
    """With --vote-residual, the vote's saved binary map as inp["vote"] (uint8, same size as the SOD map)."""
    if VOTE_RES:
        v = data.read_png(data.run_dir(sod_model, dataset, VOTE_SUB) / f"{id_}.png")
        assert v.shape == inp["sod"].shape, (dataset, id_, v.shape, inp["sod"].shape)
        inp["vote"] = v
    return inp


def features(inp, size):
    """8 x size x size float32 input tensor of one image (probs required); 9 with the vote (inp["vote"], add_vote)."""
    img = cv2.resize(inp["img"], (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    s = cv2.resize(inp["sod"], (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    n = np.stack(inp["sam"]).astype(np.float32).mean(0)
    n = cv2.resize(n, (size, size), interpolation=cv2.INTER_LINEAR)
    pr = [cv2.resize(p, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
          for p in inp["probs"]]
    parts = [img.transpose(2, 0, 1), s[None], n[None], np.stack(pr)]
    if inp.get("vote") is not None:
        parts.append(cv2.resize(inp["vote"], (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32)[None] / 255.0)
    return np.concatenate(parts).astype(np.float32)


def split_spec(spec):
    """'NAME' -> (NAME, all ids); 'NAME:A' / 'NAME:B' -> (NAME, the even / odd positions of the sorted ids)."""
    name, _, half = spec.partition(":")
    ids = data.list_ids(name)
    if half:
        if half not in ("A", "B"):
            raise ValueError(f"bad half in {spec!r}")
        ids = ids[0::2] if half == "A" else ids[1::2]
    return name, ids


EMBED_SOURCE = "sam"      # Dec 25: "dinov2" reads scripts/dinov2_embed.py's cache (256 x 32 x 32) instead of SAM's


def _embed_root():
    """Dec 27: "dinov2full" (scripts/dinov2_embed.py embed-full, 1024 x 64 x 64) is cached where DINOV2_FULL_DIR
    points (node-local disk: 8 MB per image), the others under the output root."""
    if EMBED_SOURCE == "dinov2full":
        import dinov2_embed                          # scripts/dinov2_embed.py
        return dinov2_embed.full_dir()
    return data.OUT_ROOT / {"sam": "sam_embed", "dinov2": "dinov2_embed"}[EMBED_SOURCE]


EMBED_DIM = {"sam": 256, "dinov2": 256, "dinov2full": 1024}


def load_embed(dataset, id_, flip=False):
    """SAM 2.1 image embedding (256 x 64 x 64, float32) cached by sam_embed.py; flip: that of the flipped image.
    With EMBED_SOURCE dinov2, the DINOv2 embedding (256 x 32 x 32) cached by dinov2_embed.py; dinov2full (Dec 27),
    all 1024 channels of DINOv2 at 896 pixels (1024 x 64 x 64)."""
    p = _embed_root() / dataset / f"{id_}{'_f' if flip else ''}.npy"
    return np.load(p).astype(np.float32)


_LIVE_SAM = None


def live_embed(dataset, id_):
    """Dec 16: the cached embedding if it exists, else computed now exactly as sam_embed.py computes and stores it
    (same SamRunner, float16 rounding), so the test sets need no 36 GB cache. Main process only (predict_maps).
    Dec 25: with EMBED_SOURCE dinov2, as dinov2_embed.py computes it."""
    p = _embed_root() / dataset / f"{id_}.npy"
    if p.exists():
        return np.load(p).astype(np.float32)
    global _LIVE_SAM
    if _LIVE_SAM is None:
        if EMBED_SOURCE == "dinov2full":
            import dinov2_embed
            model = dinov2_embed.build(size=dinov2_embed.SIZE_FULL)
            _LIVE_SAM = lambda img: dinov2_embed.embedding_full(model, img)
        elif EMBED_SOURCE == "dinov2":
            import dinov2_embed                          # scripts/dinov2_embed.py
            model, pca = dinov2_embed.build(), dinov2_embed.load_pca()
            _LIVE_SAM = lambda img: dinov2_embed.embedding(model, img, pca)
        else:
            from sam_embed import embedding                 # scripts/sam_embed.py (sys.path[0] is scripts/)
            from sodsam.sam_prompting import SamRunner
            sam = SamRunner()
            _LIVE_SAM = lambda img: embedding(sam, img)
    return _LIVE_SAM(data.load_image(dataset, id_)).astype(np.float32)


def embed_perm_map(sod_model, dataset, prompt):
    """Dec 21 (CVIU review): for the null of the head with SAM's image embedding, the embedding of the same OTHER image
    whose masks the null prompt carries (make_null_prompts.py --kind perm writes sam_null_perm/perm.json: id -> source)."""
    assert prompt == "null_perm", "--embed-perm needs --prompt null_perm"
    perm = json.loads((data.run_dir(sod_model, dataset, f"sam_{prompt}") / "perm.json").read_text())
    assert all(perm[i] != i for i in perm), "perm.json is not a derangement"
    return perm


class SodSamSet(Dataset):
    def __init__(self, sod_model, dataset, size, train, chans, prompt="mask_soft", embed=False, embed_perm=False):
        self.sod_model, self.size, self.train, self.chans = sod_model, size, train, chans
        self.prompt, self.embed = prompt, embed
        self.dataset, self.ids = split_spec(dataset)
        self.perm = embed_perm_map(sod_model, self.dataset, prompt) if (embed and embed_perm) else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        id_ = self.ids[i]
        inp = pipeline.load_inputs(self.sod_model, self.dataset, self.prompt, id_)
        if inp["probs"] is None:
            raise FileNotFoundError(f"no SAM probabilities for {self.dataset}/{id_}")
        add_vote(inp, self.sod_model, self.dataset, id_)
        x = features(inp, self.size)[self.chans]
        gt = cv2.resize(inp["gt"].astype(np.float32), (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        flip = self.train and np.random.rand() < 0.5
        if flip:
            x, gt = x[:, :, ::-1].copy(), gt[:, ::-1].copy()
        # the flipped sample gets the embedding of the flipped image (cached separately), not a flipped embedding
        eid = self.perm[id_] if self.perm is not None else id_
        e = load_embed(self.dataset, eid, flip) if self.embed else np.zeros(1, np.float32)
        return torch.from_numpy(x), torch.from_numpy(gt[None]), id_, torch.from_numpy(e)


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Head(nn.Module):
    """U-Net with 4 levels (32-64-128-256 channels).
    emb > 0: SAM's image embedding (emb channels, 64 x 64) is projected by a 1x1 convolution (+BN, ReLU) to
    emb_ch[0] and emb_ch[1] channels, resized bilinearly, and concatenated to the input of the last two encoder
    levels (88 x 88 and 44 x 44 for a 352 x 352 input). With emb = 0 the module (and its state dict) is the
    paper's head."""

    def __init__(self, cin=8, ch=(32, 64, 128, 256), emb=0, emb_ch=(32, 64)):
        super().__init__()
        self.emb = emb
        extra = [0] * len(ch)
        if emb:
            self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(emb, c, 1), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
                                       for c in emb_ch])
            extra[-2], extra[-1] = emb_ch
        self.enc = nn.ModuleList([block(cin + extra[0], ch[0])]
                                 + [block(ch[i] + extra[i + 1], ch[i + 1]) for i in range(len(ch) - 1)])
        self.dec = nn.ModuleList([block(ch[i + 1] + ch[i], ch[i]) for i in range(len(ch) - 1)])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x, e=None):
        skips = []
        n = len(self.enc)
        for i, enc in enumerate(self.enc):
            if self.emb and i >= n - 2:
                p = self.proj[i - (n - 2)](e)
                x = torch.cat([x, F.interpolate(p, size=x.shape[-2:], mode="bilinear", align_corners=False)], 1)
            x = enc(x)
            if i < len(self.enc) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for i in reversed(range(len(self.dec))):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = self.dec[i](torch.cat([x, skips[i]], 1))
        return self.out(x)


class VoteResHead(nn.Module):
    """--vote-residual: the gated correction g f(x) of a paper's Head f; the caller adds the vote's logit
    VOTE_SCALE (2 v - 1) (vote_logit at the head's size in training, at full size in predict_maps). g starts at 0."""

    def __init__(self, **kw):
        super().__init__()
        self.net = Head(**kw)
        self.emb = self.net.emb
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, e=None):
        return self.gate * self.net(x, e)


def vote_logit(v):
    """The vote's logit from its map in [0, 1] (a tensor at the head's size, or a full-size array)."""
    return VOTE_SCALE * (2 * v - 1)


def loss_fn(logit, gt):
    bce = F.binary_cross_entropy_with_logits(logit, gt)
    p = torch.sigmoid(logit)
    inter = (p * gt).sum((1, 2, 3))
    union = (p + gt - p * gt).sum((1, 2, 3))
    return bce + (1 - (inter + 1) / (union + 1)).mean()


@torch.no_grad()
def predict_maps(net, sod_model, dataset, size, device, out_dir=None, chans=None, prompt="mask_soft", live=False,
                 embed_perm=False):
    """Full-size uint8 maps (resized back from size x size); returns per-image metrics.
    live: embeddings missing from the cache are computed with SAM (live_embed).
    embed_perm: the embedding of the other image of the null prompt (embed_perm_map)."""
    net.eval()
    per = []
    dataset, ids = split_spec(dataset)
    get_embed = live_embed if live else load_embed
    perm = embed_perm_map(sod_model, dataset, prompt) if (net.emb and embed_perm) else None
    for id_ in ids:
        inp = pipeline.load_inputs(sod_model, dataset, prompt, id_)
        add_vote(inp, sod_model, dataset, id_)
        x = features(inp, size)
        x = torch.from_numpy(x if chans is None else x[chans])[None].to(device)
        eid = perm[id_] if perm is not None else id_
        e = torch.from_numpy(get_embed(dataset, eid))[None].to(device) if net.emb else None
        h, w = inp["sod"].shape
        if VOTE_RES:        # the vote's logit at full size plus the resized correction
            with torch.autocast(device, dtype=torch.bfloat16):
                c = net(x, e).float()[0, 0].cpu().numpy()
            z = vote_logit(inp["vote"].astype(np.float32) / 255.0) + cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR)
            m = (255.0 / (1.0 + np.exp(-z))).round().astype(np.uint8)
        else:
            with torch.autocast(device, dtype=torch.bfloat16):
                p = torch.sigmoid(net(x, e).float())[0, 0].cpu().numpy()
            m = (cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) * 255).round().astype(np.uint8)
        if out_dir is not None:
            data.write_png(out_dir / f"{id_}.png", m)
        per.append(metrics.image_scores(m, inp["gt"]))
    return metrics.aggregate(per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=352)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--train-dataset", nargs="+", default=["DUTS-TR"],
                    help="one or more datasets; NAME:A / NAME:B uses the even / odd half of its sorted ids")
    ap.add_argument("--val-datasets", nargs="+", default=data.TUNE_DATASETS)
    ap.add_argument("--test-datasets", nargs="+", default=data.EVAL_DATASETS)
    ap.add_argument("--max-train", type=int, default=0, help="debug: use only this many training images")
    ap.add_argument("--subset", type=int, default=0,
                    help="> 0: train on a fixed random subset of this many training images (Dec 24 size control)")
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--tag", default=None, help="output model name (default <sod_model>_head)")
    ap.add_argument("--inputs", nargs="+", default=["rgb", "sod", "sam"], choices=list(GROUPS))
    ap.add_argument("--prompt", default="mask_soft", help="SAM prompt whose masks and probabilities are used")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=1,
                    help="channel multiplier of the U-Net (1: 32-64-128-256, the paper's head; 2: 64-...-512)")
    ap.add_argument("--sam-embed", action="store_true",
                    help="also feed SAM 2.1's image embedding (sam_embed.py cache) into the last two encoder levels")
    ap.add_argument("--embed-live", action="store_true",
                    help="with --sam-embed: test-time embeddings missing from the cache are computed with SAM "
                         "(live_embed); training and per-epoch validation still read the cache")
    ap.add_argument("--embed-perm", action="store_true",
                    help="Dec 21: with --sam-embed and --prompt null_perm, the embedding of the other image whose "
                         "masks the null prompt carries (perm.json), so that no SAM input comes from the image itself")
    ap.add_argument("--eval-only", default=None,
                    help="path of a trained head (.pt): no training, only write and score the maps of "
                         "--val-datasets and --test-datasets with it (results/head/<tag>.json)")
    ap.add_argument("--embed-source", choices=["sam", "dinov2", "dinov2full"], default="sam",
                    help="Dec 25: with --sam-embed, the embedding fed to the head: SAM 2.1's (default) or DINOv2's "
                         "(scripts/dinov2_embed.py), as a control with a strong frozen feature that is not SAM's")
    ap.add_argument("--vote-residual", action="store_true",
                    help="Jan 1: the vote (gc_zoom maps) as a ninth input and the output = the vote + a gated "
                         "correction that starts at 0 (VoteResHead); epoch -1 (the vote itself) competes in the selection")
    ap.add_argument("--gate-lr", type=float, default=1e-2, help="--vote-residual: peak learning rate of the gate g")
    args = ap.parse_args()
    global EMBED_SOURCE, VOTE_RES
    EMBED_SOURCE = args.embed_source
    VOTE_RES = args.vote_residual
    assert args.embed_source == "sam" or args.sam_embed, "--embed-source dinov2 needs --sam-embed"
    assert not VOTE_RES or "vote" not in args.inputs, "--vote-residual adds the vote input itself"
    assert "vote" not in args.inputs or VOTE_RES, "the vote input needs --vote-residual"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    chans = channels(args.inputs + (["vote"] if VOTE_RES else []))
    tag = args.tag or f"{args.sod_model}_head"
    ckpt_dir = Path(__file__).resolve().parents[1] / "results" / "head"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    emb = EMBED_DIM[EMBED_SOURCE] if args.sam_embed else 0

    def build():
        kw = dict(cin=len(chans), ch=tuple(c * args.width for c in (32, 64, 128, 256)), emb=emb)
        return (VoteResHead(**kw) if VOTE_RES else Head(**kw)).to(device)

    if args.eval_only:
        net = build()
        net.load_state_dict(torch.load(args.eval_only, map_location=device))   # strict: architecture must match
        test = {}
        for ds in args.val_datasets + args.test_datasets:
            test[ds] = predict_maps(net, args.sod_model, ds, args.size, device,
                                    data.run_dir(tag, split_spec(ds)[0], "sod"), chans, args.prompt,
                                    live=args.embed_live, embed_perm=args.embed_perm)
            print(metrics.format_row(f"{ds} {tag}", test[ds]), flush=True)
        (ckpt_dir / f"{tag}.json").write_text(json.dumps({"args": vars(args), "test": test}, indent=1))
        return
    assert not args.embed_perm or (args.sam_embed and args.prompt == "null_perm"), "--embed-perm: --sam-embed --prompt null_perm"
    parts = [SodSamSet(args.sod_model, spec, args.size, True, chans, args.prompt, args.sam_embed, args.embed_perm)
             for spec in args.train_dataset]
    if args.subset:            # Dec 24: the decoder's size control (finetune_sam_decoder.py --subset), same subset
        assert len(parts) == 1, "--subset takes one training set"
        srng = np.random.RandomState(args.subset_seed)
        parts[0].ids = [parts[0].ids[j] for j in sorted(srng.choice(len(parts[0].ids), size=args.subset, replace=False))]
        print(f"training subset: {len(parts[0].ids)} images (subset seed {args.subset_seed}), first "
              f"{parts[0].ids[:3]}", flush=True)
    if args.max_train:
        for p in parts:
            p.ids = p.ids[:args.max_train]
    train = ConcatDataset(parts)
    print("training images", len(train), {spec: len(p) for spec, p in zip(args.train_dataset, parts)}, flush=True)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        drop_last=True, pin_memory=device == "cuda", persistent_workers=args.workers > 0)
    net = build()
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    if VOTE_RES:       # the gate at its own rate, without weight decay
        opt = torch.optim.AdamW([{"params": list(net.net.parameters()), "lr": args.lr, "weight_decay": 1e-4},
                                 {"params": [net.gate], "lr": args.gate_lr, "weight_decay": 0.0}])
        max_lr = [args.lr, args.gate_lr]
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
        max_lr = args.lr
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=args.epochs * len(loader),
                                                pct_start=0.1)
    best, log, t0 = -1.0, [], time.time()
    vi = chans.index(GROUPS["vote"][0]) if VOTE_RES else None        # the vote's channel in x
    if VOTE_RES:       # epoch -1: the untrained head, i.e. the vote itself, competes in the selection
        val = {ds: predict_maps(net, args.sod_model, ds, args.size, device, chans=chans, prompt=args.prompt,
                                embed_perm=args.embed_perm)
               for ds in args.val_datasets}
        best = float(np.mean([v["Fmax"] for v in val.values()]))
        log.append({"epoch": -1, "loss": None, "val": val, "seconds": time.time() - t0})
        print("epoch -1 (the vote) val F " + " ".join(f"{ds}:{v['Fmax']:.4f}" for ds, v in val.items()), flush=True)
        torch.save(net.state_dict(), ckpt_dir / f"{tag}.pt")
    for ep in range(args.epochs):
        net.train()
        tot = 0.0
        for x, gt, _, e in loader:
            x, gt = x.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            e = e.to(device, non_blocking=True) if emb else None
            with torch.autocast(device, dtype=torch.bfloat16):
                logit = net(x, e)
            if VOTE_RES:
                logit = vote_logit(x[:, vi:vi + 1]) + logit.float()
            loss = loss_fn(logit.float(), gt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        val = {ds: predict_maps(net, args.sod_model, ds, args.size, device, chans=chans, prompt=args.prompt,
                                embed_perm=args.embed_perm)
               for ds in args.val_datasets}
        f = float(np.mean([v["Fmax"] for v in val.values()]))
        log.append({"epoch": ep, "loss": tot / len(loader), "val": val, "seconds": time.time() - t0})
        print(f"epoch {ep} loss {tot / len(loader):.4f} val F " + " ".join(f"{ds}:{v['Fmax']:.4f}" for ds, v in val.items())
              + f" ({time.time() - t0:.0f}s)" + (f" gate {net.gate.item():+.4f}" if VOTE_RES else ""), flush=True)
        if f > best:
            best = f
            torch.save(net.state_dict(), ckpt_dir / f"{tag}.pt")
    net.load_state_dict(torch.load(ckpt_dir / f"{tag}.pt", map_location=device))
    test = {}
    for ds in args.val_datasets + args.test_datasets:
        test[ds] = predict_maps(net, args.sod_model, ds, args.size, device, data.run_dir(tag, split_spec(ds)[0], "sod"),
                                chans, args.prompt, live=args.embed_live, embed_perm=args.embed_perm)
        print(metrics.format_row(f"{ds} {tag}", test[ds]), flush=True)
    rec = {"args": vars(args), "best_val_F": best, "log": log, "test": test}
    if VOTE_RES:
        rec["best_epoch"] = max(log, key=lambda r: np.mean([v["Fmax"] for v in r["val"].values()]))["epoch"]
        rec["gate"] = float(net.gate.item())
    (ckpt_dir / f"{tag}.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
