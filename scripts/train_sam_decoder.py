#!/usr/bin/env python3
"""PackWISE-guided fine-tuning of SAM ViT-B mask decoder only.

Train split only; select best checkpoint with validation IoU. SAM image encoder and
prompt encoder remain frozen. Model checkpoint stores decoder state only.
"""
from __future__ import annotations
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rv_transfer_common import (image_path, read_image, selected_ids,
    selected_objects, decode_mask, iou_dice, dump_json, dump_csv)


def sam_with_decoder(checkpoint: Path, decoder_checkpoint: Path | None, device: str):
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    from segment_anything import SamPredictor, sam_model_registry
    sam = sam_model_registry['vit_b'](checkpoint=str(checkpoint)).to(device)
    if decoder_checkpoint is not None:
        saved = torch.load(decoder_checkpoint, map_location='cpu', weights_only=True)
        sam.mask_decoder.load_state_dict(saved['mask_decoder'])
    for p in sam.image_encoder.parameters(): p.requires_grad_(False)
    for p in sam.prompt_encoder.parameters(): p.requires_grad_(False)
    for p in sam.mask_decoder.parameters(): p.requires_grad_(True)
    sam.eval()
    return sam, SamPredictor(sam)


def augmented_box(box: np.ndarray, width: int, height: int, jitter: float, rng):
    out = box.copy()
    if jitter > 0:
        bw, bh = out[2] - out[0], out[3] - out[1]
        offsets = [rng.uniform(-jitter, jitter) for _ in range(4)]
        out += np.array([offsets[0]*bw, offsets[1]*bh, offsets[2]*bw, offsets[3]*bh], np.float32)
        out[[0,2]] = np.clip(out[[0,2]], 0, width-1)
        out[[1,3]] = np.clip(out[[1,3]], 0, height-1)
        if out[2]-out[0] < 3 or out[3]-out[1] < 3:
            return box.copy()
    return out


def logit_target(gt: np.ndarray, predictor: SamPredictor, target_hw: tuple[int, int], device: str):
    """Ground truth aligned with SAM's padded 1024x1024 input, then at 256x256.

    A plain resize to 256 is wrong for non-square source images: SAM pads on
    right/bottom prior to mask decoding.
    """
    target = torch.from_numpy(gt.astype(np.float32)).to(device)[None, None]
    target = F.interpolate(target, size=predictor.input_size, mode='nearest')
    height, width = predictor.input_size
    size = predictor.model.image_encoder.img_size
    target = F.pad(target, (0, size-width, 0, size-height))
    target = F.interpolate(target, size=target_hw, mode='nearest')
    return target


def training_step(sam, predictor, box, gt, optimizer):
    model_box = predictor.transform.apply_boxes(box[None, :], predictor.original_size)
    prompt_boxes = torch.as_tensor(model_box, dtype=torch.float32, device=sam.device)
    with torch.no_grad():
        sparse, dense = sam.prompt_encoder(points=None, boxes=prompt_boxes, masks=None)
        image_pe = sam.prompt_encoder.get_dense_pe()
    pred_logits, pred_quality = sam.mask_decoder(
        image_embeddings=predictor.features.detach(), image_pe=image_pe,
        sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
        multimask_output=False,
    )
    target = logit_target(gt, predictor, tuple(pred_logits.shape[-2:]), str(sam.device))
    bce = F.binary_cross_entropy_with_logits(pred_logits, target)
    probabilities = pred_logits.sigmoid()
    intersection = (probabilities * target).sum(dim=(2,3))
    dice = 1 - ((2*intersection + 1) / (probabilities.sum(dim=(2,3)) + target.sum(dim=(2,3)) + 1)).mean()
    with torch.no_grad():
        hard = pred_logits > sam.mask_threshold
        inter = (hard & (target > 0.5)).sum(dim=(2,3)).float()
        union = (hard | (target > 0.5)).sum(dim=(2,3)).float().clamp_min(1.)
        quality_target = inter / union
    quality_loss = F.mse_loss(pred_quality, quality_target)
    loss = bce + dice + 0.1*quality_loss
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(sam.mask_decoder.parameters(), 1.)
    optimizer.step()
    return float(loss.detach().item())


def run_split(args, split, sam, predictor, optimizer=None, epoch=0):
    from pycocotools.coco import COCO
    coco = COCO(str(args.data_root / f'{split}.json'))
    image_ids, grouped = selected_ids(coco, args.seed, args.max_train_images if optimizer else args.max_val_images)
    rows, losses, seen_images = [], [], 0
    for i, image_id in enumerate(image_ids, 1):
        try:
            image, sx, sy = read_image(image_path(args.data_root, split, coco.imgs[image_id]), args.max_side)
        except (OSError, FileNotFoundError) as exc:
            print(f'SKIP {split}/{image_id}: {exc}')
            continue
        objects = selected_objects(coco, grouped[image_id], image, sx, sy,
            args.min_area, args.max_train_objects if optimizer else args.max_val_objects,
            args.seed + epoch if optimizer else args.seed, image_id)
        if not objects:
            continue
        with torch.no_grad():
            predictor.set_image(image)
        seen_images += 1
        if optimizer is None:
            sam.mask_decoder.eval()
        else:
            sam.mask_decoder.train()
        for ann, box in objects:
            gt = decode_mask(coco, ann, image)
            if not gt.any():
                continue
            if optimizer is not None:
                rng = random.Random(args.seed + epoch*100_000 + int(ann['id']))
                box = augmented_box(box, image.shape[1], image.shape[0], args.box_jitter, rng)
                loss = training_step(sam, predictor, box, gt, optimizer)
                losses.append(loss)
            else:
                with torch.no_grad():
                    masks, _, _ = predictor.predict(box=box, multimask_output=False)
                iou, dice = iou_dice(masks[0], gt)
                rows.append({'split':split, 'epoch':epoch,'image_id':image_id,'annotation_id':ann['id'],
                    'category':coco.cats.get(ann['category_id'],{}).get('name','unknown'),
                    'method':'SAM_finetuned','iou':round(iou,6),'dice':round(dice,6)})
        if i % 25 == 0:
            print(f'{split} epoch={epoch} images={i}/{len(image_ids)} masks={len(losses) if optimizer else len(rows)}',flush=True)
    if optimizer:
        return {'images':seen_images, 'masks':len(losses), 'train_loss':round(float(np.mean(losses)),6) if losses else None}
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=Path('data/packwise'))
    p.add_argument('--checkpoint',type=Path,default=Path('checkpoints/sam_vit_b_01ec64.pth'))
    p.add_argument('--output',type=Path,default=Path('results/sam_finetune'))
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--max-side',type=int,default=1024)
    p.add_argument('--max-train-images',type=int,default=0)
    p.add_argument('--max-train-objects',type=int,default=3)
    p.add_argument('--max-val-images',type=int,default=0)
    p.add_argument('--max-val-objects',type=int,default=3)
    p.add_argument('--min-area',type=float,default=64.)
    p.add_argument('--box-jitter',type=float,default=0.,help='Optional train-only random box perturbation fraction')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=p.parse_args()
    for split in ('train','val'):
        if not (args.data_root/f'{split}.json').is_file(): p.error(f'Missing {split}.json')
    if args.device=='cuda' and not torch.cuda.is_available(): p.error('CUDA not available')
    if args.epochs<1 or args.max_side<256 or not (0<=args.box_jitter<0.5): p.error('Invalid epochs/max-side/jitter')
    args.output.mkdir(parents=True,exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    sam, predictor=sam_with_decoder(args.checkpoint,None,args.device)
    optimizer=torch.optim.AdamW(sam.mask_decoder.parameters(),lr=args.lr,weight_decay=0.01)
    best=-1.; history=[]
    for epoch in range(1,args.epochs+1):
        start=time.perf_counter()
        train_record=run_split(args,'train',sam,predictor,optimizer=optimizer,epoch=epoch)
        val_rows=run_split(args,'val',sam,predictor,epoch=epoch)
        if not val_rows: raise RuntimeError('No validation masks evaluated')
        val_iou=float(np.mean([r['iou'] for r in val_rows]))
        item={'epoch':epoch,**train_record,'val_masks':len(val_rows),'val_mean_iou':round(val_iou,6),
              'elapsed_seconds':round(time.perf_counter()-start,2)}
        history.append(item)
        print(f'EPOCH {epoch}: {item}',flush=True)
        payload={'mask_decoder':{k:v.detach().cpu() for k,v in sam.mask_decoder.state_dict().items()},
            'model':'sam_vit_b','epoch':epoch,'val_mean_iou':val_iou,'training_config':vars(args)|{'data_root':str(args.data_root),'checkpoint':str(args.checkpoint),'output':str(args.output)}}
        torch.save(payload,args.output/'last_decoder.pth')
        if val_iou>best:
            best=val_iou
            torch.save(payload,args.output/'best_decoder.pth')
            dump_csv(args.output/'best_val_predictions.csv',val_rows)
        dump_csv(args.output/'history.csv',history)
    dump_json(args.output/'training_summary.json',{'best_validation_mean_iou':best,'best_decoder':str(args.output/'best_decoder.pth'),
        'n_epochs':args.epochs,'note':'SAM decoder-only fine-tune. Image and prompt encoders frozen. Model selection uses val only. Test never used for training.'})
    print('Finished! Best decoder:',args.output/'best_decoder.pth')

if __name__=='__main__':main()
