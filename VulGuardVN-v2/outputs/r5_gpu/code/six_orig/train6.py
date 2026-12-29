"""R5.2. Fixed replication of Khánh’s R4 CodeBERT training loop on the predeclared six_orig cohort.
R4 source SHA-256 939b9fd08dc422bbdbebf64cbd2b11b5b43865bcc0b7447e065a23fed3671bb6.
CodeXGLUE ac74a628. R4 loss, optimizer, scheduling, validation and epoch tie rule retained.
Only the locked archive is accepted. The selected state is held in RAM and never exported.
"""
from pathlib import Path
from types import SimpleNamespace
import json, os, platform, random, time
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
import design6 as d

BLOCK, EPOCHS, BATCH, EVAL_BATCH, LR, EPS, WD, CLIP, SEED_REF = 400, 5, 32, 64, 2e-5, 1e-8, 0.0, 1.0, 123456


def set_seed(seed):
    random.seed(seed)
    os.environ["PYHTONHASHSEED"] = str(seed)   # sic, as in the reference
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


class Rows(Dataset):
    def __init__(self, tokenizer, functions, ids):
        self.ids = list(ids)
        self.x, self.y = [], []
        for i in self.ids:
            code = " ".join(functions[i]["func"].split())
            toks = [tokenizer.cls_token] + tokenizer.tokenize(code)[:BLOCK - 2] + [tokenizer.sep_token]
            src = tokenizer.convert_tokens_to_ids(toks)
            self.x.append(src + [tokenizer.pad_token_id] * (BLOCK - len(src)))
            self.y.append(int(functions[i]["target"]))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        return torch.tensor(self.x[k]), torch.tensor(self.y[k])


class Model(torch.nn.Module):
    """model.py of the reference (dropout on the logits, default p = 0)."""

    def __init__(self, encoder, p=0.0):
        super().__init__()
        self.encoder = encoder
        self.dropout = torch.nn.Dropout(p)

    def forward(self, input_ids, labels=None):
        logits = self.dropout(self.encoder(input_ids, attention_mask=input_ids.ne(1))[0])
        prob = torch.sigmoid(logits)
        if labels is None:
            return prob
        labels = labels.float()
        loss = torch.log(prob[:, 0] + 1e-10) * labels + torch.log((1 - prob)[:, 0] + 1e-10) * (1 - labels)
        return -loss.mean(), prob


def probabilities(model, data, device):
    loader = DataLoader(data, sampler=SequentialSampler(data), batch_size=EVAL_BATCH, num_workers=2, pin_memory=True)
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(model(x.to(device))[:, 0].float().cpu().numpy())
    model.train()
    return np.concatenate(out).astype(np.float64)


def execute(plan, pin, functions_path, model_dir, seed, out, env, rehearsal=False):
    from transformers import RobertaConfig, RobertaForSequenceClassification, RobertaTokenizer
    from transformers import get_linear_schedule_with_warmup
    import transformers
    from run6 import record_selection, save_probs, validate_run
    d.check(seed in d.SEEDS, "Seed ngoài kế hoạch")
    ref, functions = d.verify(plan, pin, functions_path)
    n_gpu = torch.cuda.device_count()
    d.check(n_gpu==2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2)), "Cần T4 ×2")
    if rehearsal:
        from run6 import rehearsal_ref
        ref=rehearsal_ref(ref,functions)
    train_ids = ref["train"]
    test_ids = ref["ids"]["test"]
    valid_ids = ref["ids"]["valid"]
    arm = "REHEARSAL" if rehearsal else "six_orig"
    a = SimpleNamespace(run="REHEARSAL_ONLY" if rehearsal else f"codebert_six_orig_{seed}", model=str(model_dir), grad_accum=1)
    device = torch.device("cuda")
    set_seed(seed)
    config = RobertaConfig.from_pretrained(a.model, local_files_only=True)
    config.num_labels = 1
    tokenizer = RobertaTokenizer.from_pretrained(a.model, local_files_only=True)
    model = Model(RobertaForSequenceClassification.from_pretrained(a.model, config=config, local_files_only=True))
    train = Rows(tokenizer, functions, train_ids)
    d.check(train.ids == ref["train"], "Thứ tự train đã thay đổi")
    (out/"train_ids.txt").write_bytes(d.ids_bytes(train.ids))
    valid = Rows(tokenizer, functions, valid_ids)
    micro = BATCH // a.grad_accum
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(train, sampler=RandomSampler(train, generator=gen), batch_size=micro, num_workers=4,
                        pin_memory=True)
    updates_per_epoch = -(-len(loader) // a.grad_accum)
    epochs = EPOCHS
    max_steps = EPOCHS * updates_per_epoch          # schedule always spans the 5 planned epochs
    model.to(device)
    no_decay = ["bias", "LayerNorm.weight"]
    groups = [{"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
               "weight_decay": WD},
              {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
               "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=LR, eps=EPS)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=max_steps * 0.1,
                                                num_training_steps=max_steps)
    net = torch.nn.DataParallel(model) if n_gpu > 1 else model
    receipt = dict(run=a.run, seed=seed, arm=arm, n_train=len(train), n_gpu=n_gpu,
                   gpu=[torch.cuda.get_device_name(i) for i in range(n_gpu)], micro_batch=micro,
                   grad_accum=a.grad_accum, global_batch=BATCH, batches_per_epoch=len(loader),
                   updates_per_epoch=updates_per_epoch, max_steps=max_steps, warmup_steps=max_steps * 0.1,
                   versions=dict(python=platform.python_version(), torch=torch.__version__,
                                 transformers=transformers.__version__, numpy=np.__version__),
                   epochs=[])
    expected=2 if rehearsal else 403
    d.check(len(loader)==expected and max_steps==5*expected, "Sai lịch R4")
    best_acc, best_epoch, vprobs = -1.0, None, {}
    net.zero_grad()
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        if n_gpu:
            torch.cuda.synchronize()
        losses = []
        for step, (x, y) in enumerate(loader):
            loss, _ = net(x.to(device), y.to(device))
            if n_gpu > 1:
                loss = loss.mean()
            if a.grad_accum > 1:
                loss = loss / a.grad_accum
            loss.backward()
            grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            if rehearsal:
                d.check(bool(torch.isfinite(loss)) and bool(torch.isfinite(grad_norm)), "Loss hoặc gradient lỗi")
            losses.append(loss.item())
            if (step + 1) % a.grad_accum == 0 or step + 1 == len(loader):
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
        if n_gpu:
            torch.cuda.synchronize()
        rec = dict(epoch=epoch, train_seconds=time.time() - t0, mean_loss=float(np.mean(losses)),
                   max_memory_gb=[torch.cuda.max_memory_allocated(i) / 2**30 for i in range(n_gpu)])
        t1 = time.time()
        p = probabilities(net, valid, device)
        acc = round(float(np.mean((p > 0.5) == np.array(valid.y))), 4)
        vprobs[f"p{epoch}"] = p
        rec.update(valid_seconds=time.time() - t1, valid_acc=acc)
        if acc > best_acc:                       # reference rule: strict improvement keeps the earliest epoch
            best_acc, best_epoch = acc, epoch
            best_state = {k:v.detach().to("cpu",copy=True) for k,v in model.state_dict().items()}
        receipt["epochs"].append(rec)
        d.check(bool(np.isfinite(rec["mean_loss"])), "Loss không hữu hạn")
        if not rehearsal:
            print(json.dumps(rec), flush=True)
    receipt["total_train_loop_seconds"] = time.time() - t_start
    if rehearsal:
        d.check(all(torch.cuda.max_memory_allocated(i)>0 for i in range(2)), "Chưa dùng đủ hai GPU")
    save_probs(out/"valid.csv", valid.ids, vprobs, rehearsal=rehearsal)
    selected = record_selection(out, ref, pin, seed)
    d.check(selected["best_epoch"] == best_epoch, "Hai cách chọn epoch không khớp")
    test = Rows(tokenizer, functions, test_ids)
    t2=time.time()
    p_last=probabilities(net,test,device)
    if rehearsal:
        # Always test the restore path during rehearsal, even on an epoch-five tie.
        model.load_state_dict(best_state)
        restored=probabilities(net,test,device)
        if best_epoch==EPOCHS:
            d.check(np.allclose(restored,p_last,atol=1e-6),"Lỗi khôi phục trọng số")
            p_best=p_last
        else:
            p_best=restored
    elif best_epoch==EPOCHS:
        p_best=p_last
    else:
        model.load_state_dict(best_state)
        p_best=probabilities(net,test,device)
    del best_state
    save_probs(out/"test.csv",test.ids,dict(p_best=p_best,p_last=p_last),rehearsal=rehearsal)
    receipt.update(best_epoch=best_epoch,test_seconds=time.time()-t2,total_seconds=time.time()-t_start,
                   lock=pin,environment=env,finished_utc=d.utc(),
                   files={n:d.digest(out/n) for n in ("train_ids.txt","valid.csv","selection.json","test.csv")})
    (out/"receipt.json").write_bytes(d.dump(receipt))
    validate_run(out,ref,pin,seed,rehearsal=rehearsal)
    if rehearsal:
        return dict(status="REHEARSAL_OK", steps=max_steps, original_valid_scored=0,
                    original_test_scored=0, restored=True, partition=[64,64,64])
