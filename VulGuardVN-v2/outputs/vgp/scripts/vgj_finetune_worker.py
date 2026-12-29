"""Cross-fitted UniXcoder fine-tuning for a subset of folds (v2.prefilter.finetune logic + fp16 AMP + session deadline).

Writes artifacts/<run>/<dataset>/finetune/fold{k}/pred.npz exactly like v2.prefilter.finetune.crossfit, which then loads
every fold and assembles features/finetune_logit.npy. Exit code 3 = stopped at a safe point because of the deadline."""
import argparse
import json
import os
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--artifacts', required=True)
    ap.add_argument('--dataset', default='devign')
    ap.add_argument('--folds', required=True)
    ap.add_argument('--deadline', type=float, default=0.0, help='unix time; 0 = none')
    ap.add_argument('--amp', type=int, default=1)
    ap.add_argument('--grad-checkpointing', type=int, default=0)
    args = ap.parse_args()
    sys.path.insert(0, args.src)
    os.environ['VG2_ARTIFACTS'] = args.artifacts

    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from v2.common import atomic_savez, atomic_write_text
    from v2.config import load_config, resolve_project_path
    from v2.data.io import load_records
    from v2.prefilter import finetune as ft

    cfg = load_config('prefilter')['finetune']
    model_dir = resolve_project_path(load_config('prefilter')['features']['unixcoder']['model_dir'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = bool(args.amp) and device.type == 'cuda'
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    records = load_records(args.dataset, ['id', 'code', 'label', 'subset', 'pair_id', 'in_main'])
    codes, labels = records['code'].tolist(), records['label'].to_numpy()
    train_mask = records['subset'].isin(ft.TRAIN_SUBSETS).to_numpy()
    k = int(cfg['folds'])
    folds = ft._assign_folds(records, train_mask, k, int(cfg['seed']))
    other_idx = np.flatnonzero(~train_mask)
    root = ft.finetune_dir(args.dataset)

    def out_of_time(extra_seconds: float = 0.0) -> bool:
        return bool(args.deadline) and time.time() + extra_seconds > args.deadline

    @torch.no_grad()
    def predict(model, index):
        model.eval()
        order = np.argsort([len(codes[i]) for i in index], kind='stable')
        out = np.zeros(len(index), dtype=np.float32)
        for start in range(0, len(order), 64):
            positions = order[start: start + 64]
            enc = tokenizer([codes[i] for i in index[positions]], truncation=True, max_length=int(cfg['max_len']),
                            padding=True, return_tensors='pt')
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(enc['input_ids'].to(device), enc['attention_mask'].to(device))
            out[positions] = logits.float().cpu().numpy()
        return out

    def train_fold(fold, train_idx, fold_dir):
        seed = int(cfg['seed']) + fold
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = ft.Classifier(model_dir, checkpointing=bool(args.grad_checkpointing)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg['lr']), weight_decay=float(cfg['weight_decay']))
        try:
            scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        n_pos = int(labels[train_idx].sum())
        pos_weight = torch.tensor(min((len(train_idx) - n_pos) / max(n_pos, 1), float(cfg['pos_weight_cap'])),
                                  device=device)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        batch_size, accum, epochs = int(cfg['batch_size']), int(cfg['grad_accum']), int(cfg['epochs'])
        bucketing = bool(cfg.get('length_bucketing', False))
        lengths = np.array([len(code) for code in codes])
        n_batches = len(ft._epoch_batches(train_idx, lengths, batch_size, np.random.default_rng(0), bucketing))
        total_steps = max(1, epochs * (n_batches // accum))
        scheduler = None
        if cfg.get('lr_schedule', 'constant') == 'linear':
            from transformers import get_linear_schedule_with_warmup
            scheduler = get_linear_schedule_with_warmup(optimizer, int(float(cfg.get('warmup_ratio', 0.0)) * total_steps),
                                                        total_steps)
        start_epoch, ckpt = 0, fold_dir / 'ckpt.pt'
        if ckpt.exists():
            state = torch.load(ckpt, map_location='cpu', weights_only=False)
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            if scheduler is not None and state.get('scheduler'):
                scheduler.load_state_dict(state['scheduler'])
            if state.get('scaler'):
                scaler.load_state_dict(state['scaler'])
            start_epoch = int(state['epoch'])
            del state
            rng = np.random.default_rng(seed + 1000 * start_epoch)
            print(f'fold {fold}: resumed after epoch {start_epoch}', flush=True)
        target = torch.tensor(labels, dtype=torch.float32)
        epoch_seconds = None
        for epoch in range(start_epoch, epochs):
            if out_of_time(1.15 * epoch_seconds if epoch_seconds else 0.0):
                print(f'fold {fold}: deadline before epoch {epoch + 1}', flush=True)
                return None
            model.train()
            started, step, total = time.perf_counter(), 0, 0.0
            batches = ft._epoch_batches(rng.permutation(train_idx), lengths, batch_size, rng, bucketing)
            for index in batches:
                if out_of_time():
                    print(f'fold {fold}: deadline inside epoch {epoch + 1} - this epoch restarts next session', flush=True)
                    return None
                enc = tokenizer([codes[i] for i in index], truncation=True, max_length=int(cfg['max_len']),
                                padding=True, return_tensors='pt')
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(enc['input_ids'].to(device), enc['attention_mask'].to(device))
                loss = loss_fn(logits.float(), target[index].to(device)) / accum
                scaler.scale(loss).backward()
                total += float(loss.item()) * accum
                step += 1
                if step % accum == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    if scheduler is not None:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if step % 200 == 0:
                    rate = step * batch_size / (time.perf_counter() - started)
                    eta = (len(batches) - step) * batch_size / max(rate, 1e-6) / 60
                    print(f'fold {fold} epoch {epoch + 1}/{epochs} step {step}/{len(batches)} loss {total / step:.4f} '
                          f'| {rate:.1f} samples/s | epoch ETA {eta:.0f} min', flush=True)
            optimizer.zero_grad(set_to_none=True)
            tmp = ckpt.with_name('.ckpt.pt.tmp')
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch + 1,
                        'scheduler': scheduler.state_dict() if scheduler is not None else None,
                        'scaler': scaler.state_dict()}, tmp)
            tmp.replace(ckpt)
            epoch_seconds = time.perf_counter() - started
            print(f'fold {fold} epoch {epoch + 1} done in {epoch_seconds / 60:.1f} min', flush=True)
        return model

    for fold in [int(f) for f in args.folds.split(',') if f.strip()]:
        fold_dir = root / f'fold{fold}'
        fold_dir.mkdir(parents=True, exist_ok=True)
        pred_path = fold_dir / 'pred.npz'
        if pred_path.exists():
            print(f'fold {fold}: already done', flush=True)
            continue
        holdout = np.flatnonzero(folds == fold)
        fit = np.flatnonzero(train_mask & (folds != fold))
        rng = np.random.default_rng(int(cfg['seed']) + fold)
        pos, neg = fit[labels[fit] == 1], fit[labels[fit] == 0]
        if len(neg) > int(cfg['max_neg']):
            neg = rng.choice(neg, size=int(cfg['max_neg']), replace=False)
        fit = np.concatenate([pos, neg])
        print(f'fold {fold}/{k}: fine-tune on {len(fit)} ({len(pos)} positive), predict {len(holdout)} held-out + '
              f'{len(other_idx)} other on {device} (amp={use_amp})', flush=True)
        model = train_fold(fold, fit, fold_dir)
        if model is None:
            return 3
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        holdout_logit = predict(model, holdout)
        other_logit = predict(model, other_idx)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        if cfg.get('save_models', True):
            torch.save({k_: v.half() for k_, v in model.state_dict().items()}, fold_dir / 'model.pt')
        atomic_write_text(fold_dir / 'timing.json', json.dumps({
            'predict_seconds': seconds, 'predicted_functions': int(len(holdout) + len(other_idx)),
            'seconds_per_function': seconds / max(len(holdout) + len(other_idx), 1), 'device': str(device),
            'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu', 'amp': use_amp}))
        atomic_savez(pred_path, holdout=holdout, holdout_logit=holdout_logit, other_logit=other_logit)
        (fold_dir / 'ckpt.pt').unlink(missing_ok=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    return 0


if __name__ == '__main__':
    sys.exit(main())
