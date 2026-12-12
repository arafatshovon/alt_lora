"""Single-GPU benchmark. Run via notebook or `python benchmark.py --help`."""
import argparse, csv, hashlib, itertools, json, math, os, random, subprocess, sys, time, traceback
from pathlib import Path
ROOT = Path(os.environ['LORA_PROJECT_ROOT']).resolve()
# Set cache paths BEFORE importing any ML libraries. No HOME overrides.
for key, rel in {'HF_HOME':'cache/huggingface','HF_DATASETS_CACHE':'cache/datasets',
 'HUGGINGFACE_HUB_CACHE':'cache/huggingface/hub','HF_XET_CACHE':'cache/xet',
 'TORCH_HOME':'cache/torch','XDG_CACHE_HOME':'cache/xdg','TMPDIR':'tmp',
 'TEMP':'tmp','TMP':'tmp','TRITON_CACHE_DIR':'cache/triton','CUDA_CACHE_PATH':'cache/cuda',
 'MPLCONFIGDIR':'cache/matplotlib','PIP_CACHE_DIR':'cache/pip'}.items():
    p=ROOT/rel; p.mkdir(parents=True,exist_ok=True); os.environ[key]=str(p)
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['USE_TF']='0'; os.environ['USE_FLAX']='0'
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
os.environ.setdefault('OMP_NUM_THREADS','8')
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
# Both custom-algorithm imports refer to this same execution namespace.
sys.modules['algorithms'] = sys.modules[__name__]
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(x,indent=2,default=str),encoding='utf-8'); t.replace(p)
def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()[:16]
def csv_write(p,rows):
    if not rows:return
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def local_path(s):
    p=(ROOT/s).resolve()
    if not p.is_relative_to(ROOT):raise ValueError('All project paths must remain inside '+str(ROOT))
    return p

def validate(c):
    for k,cat in [('models','model_catalog'),('methods','method_catalog'),('datasets','dataset_catalog')]:
        if not c[k] or len(set(c[k]))!=len(c[k]):raise ValueError(k+' must be nonempty and unique')
        for x in c[k]:
            if x not in c[cat]:raise ValueError(f'Unknown {k}: {x}')
    if not c['seeds'] or len(set(c['seeds']))!=len(c['seeds']) or any(type(s)!=int or s<0 for s in c['seeds']):raise ValueError('Use unique nonnegative integer seeds')
    if c['effective_batch']!=32 or c['max_micro_batch']!=32:raise ValueError('This policy requires effective_batch=32 and max_micro_batch=32')
    for k in ['epochs','effective_batch','max_micro_batch','max_prompt_tokens','max_answer_tokens','generation_new_tokens']:
        if type(c[k])!=int or c[k]<1:raise ValueError(k+' must be a positive integer')
    if not 0<c['memory_fraction']<1 or c['headroom_gib']<0:raise ValueError('Invalid memory budget')
    for name in c['methods']:
        m=c['method_catalog'][name]
        if m['algorithm'] not in ['base','lora','altlora','split_altlora','full']:raise ValueError('Implement new algorithms before registering them')
        if m.get('quantized') and m['algorithm'] not in ['lora','base']:raise ValueError('4-bit currently supports standard LoRA/base only')
        if m['algorithm']=='split_altlora' and m['rank']%2:raise ValueError('Split-AltLoRA needs even rank')
    for model,method in itertools.product(c['models'],c['methods']):
        ms=c['model_catalog'][model];mt=c['method_catalog'][method]
        if ms['params_b']>3.1 and not mt.get('quantized'):raise ValueError(f'{model}/{method}: larger models require a 4-bit method on this GPU')
        if mt['algorithm']=='full' and ms['params_b']>.5:raise ValueError('Full fine-tuning restricted to <=0.5B; adapters for larger models')
    return c

def plan(c):
    return [dict(model=m,method=a,dataset=d,seed=s,split_seed=s) for m,d,a,s in itertools.product(c['models'],c['datasets'],c['methods'],c['seeds'])]



DIAGNOSTIC_CONTEXT = {}
class NumericalFailure(FloatingPointError):
    pass

def require_finite(value, name):
    import torch
    ok = bool(torch.isfinite(value.detach()).all()) if torch.is_tensor(value) else math.isfinite(float(value))
    if not ok:
        raise NumericalFailure(f'Non-finite {name}; context={DIAGNOSTIC_CONTEXT}')

def check_model_state(model, optimizer=None, gradients=False, all_parameters=False):
    import torch
    for name, parameter in model.named_parameters():
        if all_parameters or parameter.requires_grad:
            require_finite(parameter, 'parameter '+name)
        if gradients and parameter.grad is not None:
            require_finite(parameter.grad, 'gradient '+name)
    if optimizer is not None:
        for index, state in enumerate(optimizer.state.values()):
            for name, value in state.items():
                if torch.is_tensor(value):require_finite(value, f'optimizer state {index}/{name}')


# Workers emit throttled progress events; the notebook updates ONE display.
class WorkerProgress:
    def __init__(self, iterable=None, total=None, desc='', **kwargs):
        self.iterable=iterable;self.total=total if total is not None else len(iterable)
        self.desc=desc;self.n=0;self.last=0.;self.closed=False
        self.emit(True)
    def emit(self,force=False):
        now=time.monotonic()
        if force or now-self.last>=1.0:
            print('__LORA_PROGRESS__'+json.dumps({'desc':self.desc,'n':self.n,'total':self.total,'closed':self.closed}),flush=True)
            self.last=now
    def update(self,n=1):self.n+=n;self.emit()
    def set_postfix(self,*args,**kwargs):pass
    def __iter__(self):
        try:
            for item in self.iterable:
                yield item
                self.update()
        finally:self.close()
    def close(self):
        if not self.closed:
            self.closed=True;self.emit(True)
    @staticmethod
    def write(message):print(message,flush=True)


def job_folder_name(job):
    import re
    parts=[job['model'],job['dataset'],job['method'],'seed'+str(job['seed'])]
    label='_'.join(re.sub(r'[^A-Za-z0-9_-]+','-',str(x)).strip('-')[:60] for x in parts)
    return label+'_'+digest(job)[:8]


class GPUMemoryMonitor:
    """Sample this worker's PyTorch allocator, not whole-device utilization."""
    def __init__(self,path,interval=0.5):
        self.path=Path(path);self.interval=float(interval);self.samples=0
        self.area_alloc=0.;self.area_reserved=0.;self.previous=None;self.error=None
    def sample(self):
        import torch
        now=time.perf_counter()
        allocated=torch.cuda.memory_allocated(0)/2**30
        reserved=torch.cuda.memory_reserved(0)/2**30
        if self.previous is not None:
            t,a,r=self.previous;dt=now-t
            self.area_alloc+=dt*(a+allocated)/2
            self.area_reserved+=dt*(r+reserved)/2
        self.previous=(now,allocated,reserved);self.samples+=1
        self.file.write(json.dumps({'seconds':now-self.start_time,'allocated_gib':allocated,'reserved_gib':reserved})+'\n')
        self.file.flush()
    def start(self):
        import torch,threading
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.file=self.path.open('w',encoding='utf-8');self.event=threading.Event()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats(0)
        self.start_time=time.perf_counter();self.sample()
        def poll():
            try:
                while not self.event.wait(self.interval):self.sample()
            except Exception as exc:self.error=repr(exc)
        self.thread=threading.Thread(target=poll,daemon=True);self.thread.start()
        return self
    def stop(self):
        import torch
        torch.cuda.synchronize();self.event.set();self.thread.join()
        try:self.sample()
        finally:self.file.close()
        duration=self.previous[0]-self.start_time
        return {'seconds':duration,'sample_count':self.samples,'sample_interval_seconds':self.interval,
                'average_allocated_gib':self.area_alloc/duration if duration else self.previous[1],
                'average_reserved_gib':self.area_reserved/duration if duration else self.previous[2],
                'peak_allocated_gib':torch.cuda.max_memory_allocated(0)/2**30,
                'peak_reserved_gib':torch.cuda.max_memory_reserved(0)/2**30,
                'sampling_error':self.error,
                'definition':'time-weighted trapezoidal estimate of sampled process PyTorch memory; peaks from allocator counters; GiB'}


def combine_memory_periods(periods):
    seconds=sum(x['seconds'] for x in periods)
    return {'seconds':seconds,'sample_count':sum(x['sample_count'] for x in periods),
            **{f'average_{kind}_gib':sum(x[f'average_{kind}_gib']*x['seconds'] for x in periods)/seconds if seconds else None
               for kind in ['allocated','reserved']},
            **{f'peak_{kind}_gib':max((x[f'peak_{kind}_gib'] for x in periods),default=None)
               for kind in ['allocated','reserved']}}


def parameter_activity(model,kind):
    trainable=[p for p in model.parameters() if p.requires_grad] if kind!='base' else []
    count=sum(p.numel() for p in trainable)
    if kind=='altlora':
        even=sum(p.numel() for p in trainable if getattr(p,'_alt_role',None)=='right')
        odd=sum(p.numel() for p in trainable if getattr(p,'_alt_role',None)=='left')
    elif kind=='split_altlora':even=odd=count//2
    else:even=odd=count
    return {'total_parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':count,
            'active_parameters_per_step':even,'active_parameters_on_odd_steps':odd,
            'active_parameter_fraction_per_step':even/count if count else 0.,
            'active_parameter_fraction_on_odd_steps':odd/count if count else 0.,
            'masked_gradient_backend':{'altlora':'whole_factor_custom_autograd','split_altlora':'half_rank_matmul_custom_autograd'}.get(kind,'standard_autograd'),
            'update_count_definition':'optimizer applications to eligible coordinates, not measured nonzero changes; phase 0 is zero-based even'}


def update_counts(start,end,activity):
    even=(end+1)//2-(start+1)//2;odd=end-start-even
    return {'optimizer_updates':end-start,'phase0_updates':even,'phase1_updates':odd,
            'eligible_parameter_element_updates':even*activity['active_parameters_per_step']+odd*activity['active_parameters_on_odd_steps']}


def save_split_artifacts(splits,run):
    with (run/'split_manifest.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['source_row_id','split']);w.writeheader()
        for split,rows in splits.items():
            # Output audit copies only: the original inputs remain unchanged.
            write(run/(split+'_rows.json'),rows)
            for row in rows:w.writerow({'source_row_id':row['id'],'split':split})


def save_training_reports(run,j,c,activity,periods,epochs,history,step):
    memory=combine_memory_periods(periods)
    seconds=memory['seconds']
    token_total=sum(x.get('target_tokens',0) for x in history)
    train_loss=sum(x['loss']*x.get('target_tokens',0) for x in history)/token_total if token_total else None
    result={**j,**activity,**update_counts(0,step,activity),'training_status':'success' if step else 'not_trained','training_error':'',
        'training_gpu_count':1 if step else 0,'micro_batch_size_per_gpu':c['_micro_batch'],
        'gradient_accumulation_steps':c['effective_batch']//c['_micro_batch'],
        'effective_batch_size':c['effective_batch'],'learning_rate':c['method_catalog'][j['method']].get('lr'),
        'training_seconds':seconds,'training_wall_hours':seconds/3600,'gpu_hours':seconds/3600,
        'training_average_allocated_gib':memory['average_allocated_gib'],
        'training_average_reserved_gib':memory['average_reserved_gib'],
        'gpu0_peak_allocated_gb':memory['peak_allocated_gib'],'sum_peak_allocated_gb':memory['peak_allocated_gib'],
        'gpu0_peak_reserved_gb':memory['peak_reserved_gib'],'sum_peak_reserved_gb':memory['peak_reserved_gib'],
        'train_examples':c['_train_examples'],'epochs':len(epochs),'train_loss':train_loss,
        'global_steps_completed':step,'artifact_dir':str(run),
        'memory_units':'GiB (legacy *_gb field names retained)',
        'training_time_definition':'training epoch loops only; excludes validation, model loading, checkpoint saving and evaluation'}
    write(run/('training_'+j['method']+'.json'),result)
    write(run/(j['method']+'_training_usage.json'),result)
    write(run/(j['method']+'_rank0_usage.json'),{'rank':0,**memory,'training_seconds':seconds})
    write(run/'training_memory_summary.json',memory);csv_write(run/'epoch_summary.csv',epochs)
    return result


import re, random, math
def _prompt_key(row):
    return re.sub(r'\s+', ' ', row['prompt']).strip().casefold()


def partition(ds, cfg):
    """Custom seeded 80/10/10 partition of all labeled rows, grouped by prompt."""
    rng = random.Random(cfg['seed'])
    rows = list(ds['rows'])
    for part in ds.get('official', {}).values():
        rows.extend(part.get('rows', []))
    splits = _group_split(rows, rng, (.80, .10, .10))
    seen = {k: {_prompt_key(r) for r in v} for k,v in splits.items()}
    for a,b in (('train','val'),('train','test'),('val','test')):
        if seen[a] & seen[b]:
            raise AssertionError('Cross-split prompt leakage')
    ds['cross_split_duplicate_report'] = {
        'policy': 'pooled_80_10_10', 'split_seed': cfg['seed'],
        'note': 'Official splits pooled; equal normalized prompts kept together.'}
    return splits

def _group_split(rows, rng, fractions):
    groups = {}
    for row in rows:
        groups.setdefault(_prompt_key(row), []).append(row)
    keys = list(groups)
    if len(keys) < 3:
        raise ValueError('At least three unique prompts needed for splitting')
    rng.shuffle(keys)
    size = len(keys)
    n_val = round(size * fractions[1]) if fractions[1] else 0
    n_test = round(size * fractions[2]) if fractions[2] else 0
    if fractions[1]: n_val = max(1, n_val)
    if fractions[2]: n_test = max(1, n_test)
    n_train = size - n_val - n_test
    if n_train < 1: raise ValueError('No training prompts after split')
    slices = {'train': keys[:n_train], 'val': keys[n_train:n_train+n_val],
              'test': keys[n_train+n_val:]}
    return {label: [item for key in subset for item in groups[key]]
            for label, subset in slices.items()}

def normalize_text(x):return ' '.join(re.findall(r'\w+',x.casefold()))

def numeric_final(x):
 x=str(x); tail=x.split('####')[-1]
 nums=re.findall(r'[-+]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)',tail)
 if not nums:return None
 try:return float(nums[-1].replace(',',''))
 except ValueError:return None

def decipher_three_letters(text):
 found=list(dict.fromkeys(re.findall(r'(?<![A-Za-z])[A-Z]{3}(?![A-Za-z])',str(text))))
 return found[0] if len(found)==1 else ''

def rouge_l_f1(pred, gold):
    """Token-level ROUGE-L F1, computed directly without external packages."""
    a = normalize_text(pred).split()
    b = normalize_text(gold).split()
    if not a or not b:
        return float(not a and not b)
    old = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = old[j-1]+1 if x == y else max(old[j], cur[j-1])
        old = cur
    lcs = old[-1]
    return 2*lcs/(len(a)+len(b))

def token_f1(pred,gold):
 from collections import Counter
 p=normalize_text(pred).split(); g=normalize_text(gold).split()
 if not p and not g:return 1.0
 if not p or not g:return 0.0
 common=sum((Counter(p)&Counter(g)).values())
 return (2*common/(len(p)+len(g)))





"""Preserved custom algorithms and assertions from the latest Kaggle notebook."""
import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as PeftLoraLinear

ALT_STEP = [0]             # phase is advanced exactly ONCE per optimizer step
CUSTOM_METHOD = ['lora']  # each spawned process trains only one method
_ORIGINAL_PEFT_FORWARD = PeftLoraLinear.forward


def build_lora_config(hparams):
    from peft import LoraConfig, TaskType
    return LoraConfig(
        r=int(hparams['rank']), lora_alpha=int(hparams['alpha']),
        lora_dropout=float(hparams['dropout']),
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        bias='none', task_type=TaskType.CAUSAL_LM,
    )


# =====================================================================
# 2. AltLoRA DEFINITION: WHOLE B, THEN WHOLE A
# =====================================================================
# A_left initially Gaussian, B_right initially zero.
# Even phase: update B_right only. Odd phase: update A_left only.
# Full low-rank forward and FULL input gradient on every step.
class AltLoRABranch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, right, left, scale, phase):
        x2 = x.reshape(-1, x.shape[-1]).float().contiguous()
        with torch.autocast(device_type=x.device.type, enabled=False):
            right32 = right.float()
            left32 = left.float()
            hidden = F.linear(x2, right32)
            output = F.linear(hidden, left32) * float(scale)
        ctx.save_for_backward(x2, right32, left32, hidden)
        ctx.original_shape = tuple(x.shape)
        ctx.x_dtype, ctx.right_dtype, ctx.left_dtype = x.dtype, right.dtype, left.dtype
        ctx.scale, ctx.phase = float(scale), int(phase)
        return output.reshape(*x.shape[:-1], left.shape[0])

    @staticmethod
    def backward(ctx, dy):
        x, right, left, hidden = ctx.saved_tensors
        with torch.autocast(device_type=dy.device.type, enabled=False):
            gy = dy.reshape(-1, dy.shape[-1]).float().contiguous() * ctx.scale
            q = gy @ left
            grad_x = q @ right
            if ctx.phase % 2 == 0:
                grad_right = q.T @ x
                grad_left = torch.zeros_like(left)
            else:
                grad_right = torch.zeros_like(right)
                grad_left = gy.T @ hidden
        return (grad_x.reshape(ctx.original_shape).to(ctx.x_dtype),
                grad_right.to(ctx.right_dtype), grad_left.to(ctx.left_dtype), None, None)


# =====================================================================
# 3. Split-AltLoRA DEFINITION: (B1,A2), THEN (A1,B2)
# =====================================================================
# A_left = [A1 | A2], B_right = [B1; B2].
# Initialize A1 ~ Normal(0,0.02^2), B1 = 0, A2 = 0, B2 ~ Normal.
# Even phase: update B1 and A2. Odd phase: update A1 and B2.
# Grad tensors have full shapes with inactive halves zero, for DDP.
class SplitAltLoRABranch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, right, left, scale, phase):
        if right.shape[0] % 2 or left.shape[1] != right.shape[0]:
            raise ValueError('Split-AltLoRA requires matching, even rank')
        x2 = x.reshape(-1, x.shape[-1]).float().contiguous()
        with torch.autocast(device_type=x.device.type, enabled=False):
            right32 = right.float()
            left32 = left.float()
            hidden = F.linear(x2, right32)
            output = F.linear(hidden, left32) * float(scale)
        ctx.save_for_backward(x2, right32, left32, hidden)
        ctx.original_shape = tuple(x.shape)
        ctx.x_dtype, ctx.right_dtype, ctx.left_dtype = x.dtype, right.dtype, left.dtype
        ctx.scale, ctx.phase = float(scale), int(phase)
        return output.reshape(*x.shape[:-1], left.shape[0])

    @staticmethod
    def backward(ctx, dy):
        x, right, left, hidden = ctx.saved_tensors
        mid = right.shape[0] // 2
        with torch.autocast(device_type=dy.device.type, enabled=False):
            gy = dy.reshape(-1, dy.shape[-1]).float().contiguous() * ctx.scale
            q = gy @ left
            grad_x = q @ right
            grad_right = torch.zeros_like(right)
            grad_left = torch.zeros_like(left)
            if ctx.phase % 2 == 0:
                grad_right[:mid] = q[:, :mid].T @ x
                grad_left[:, mid:] = gy.T @ hidden[:, mid:]
            else:
                grad_left[:, :mid] = gy.T @ hidden[:, :mid]
                grad_right[mid:] = q[:, mid:].T @ x
        return (grad_x.reshape(ctx.original_shape).to(ctx.x_dtype),
                grad_right.to(ctx.right_dtype), grad_left.to(ctx.left_dtype), None, None)


def _custom_peft_forward(layer, x, *args, **kwargs):
    if layer.disable_adapters or layer.merged or 'adapter_names' in kwargs or 'alora_offsets' in kwargs:
        return _ORIGINAL_PEFT_FORWARD(layer, x, *args, **kwargs)
    layer._check_forward_args(x, *args, **kwargs)
    result = layer.base_layer(x, *args, **kwargs)
    for name in layer.active_adapters:
        if name not in layer.lora_A:
            continue
        if getattr(layer, 'use_dora', {}).get(name, False):
            raise RuntimeError('Custom alternating methods require vanilla LoRA, not DoRA')
        right = layer.lora_A[name].weight
        left = layer.lora_B[name].weight
        x_drop = layer.lora_dropout[name](x.to(right.dtype))
        operation = AltLoRABranch if CUSTOM_METHOD[0] == 'altlora' else SplitAltLoRABranch
        update = operation.apply(x_drop, right, left, float(layer.scaling[name]), ALT_STEP[0])
        result = result + update.to(result.dtype)
    return result


def configure_alternating(model, method):
    """Tag and initialize adapter factors, patch vanilla PEFT forward."""
    CUSTOM_METHOD[0] = method
    ALT_STEP[0] = 0
    seen = 0
    for layer in model.modules():
        if not isinstance(layer, PeftLoraLinear):
            continue
        for name in layer.active_adapters:
            if name not in layer.lora_A:
                continue
            right = layer.lora_A[name].weight   # user's B_right
            left = layer.lora_B[name].weight    # user's A_left
            with torch.no_grad():
                if method == 'altlora':
                    left.normal_(0.0, 0.02)
                    right.zero_()
                elif method == 'split_altlora':
                    rank = right.shape[0]
                    if rank % 2:
                        raise ValueError('Split-AltLoRA requires even rank')
                    mid = rank // 2
                    left[:, :mid].normal_(0.0, 0.02)  # A1
                    left[:, mid:].zero_()            # A2
                    right[:mid].zero_()              # B1
                    right[mid:].normal_(0.0, 0.02)    # B2
                else:
                    raise ValueError(method)
            right._alt_role = 'right'
            left._alt_role = 'left'
            seen += 2
    if seen == 0:
        raise RuntimeError(f'No PEFT LoRA projection factors found for {method}')
    PeftLoraLinear.forward = _custom_peft_forward


# =====================================================================
# 4. ALTERNATING OPTIMIZERS: only update active factor/half and its moments
# =====================================================================


class AlternatingAdamW(torch.optim.Optimizer):
    """AdamW for both alternating methods; inactive moments frozen."""
    def __init__(self, params, lr=2e-4, weight_decay=0.0,
                 betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay,
                                      betas=betas, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group['lr'], group['weight_decay']
            beta1, beta2 = group['betas']
            eps = group['eps']
            for p in group['params']:
                if p.grad is None:
                    continue
                role = getattr(p, '_alt_role', None)
                if role not in ('left', 'right'):
                    raise RuntimeError('Unexpected parameter in alternating optimizer')
                state = self.state[p]
                if CUSTOM_METHOD[0] == 'altlora':
                    active_role = 'right' if ALT_STEP[0] % 2 == 0 else 'left'
                    if role != active_role:
                        continue
                    if not state:
                        state.update(m=torch.zeros_like(p), v=torch.zeros_like(p), step=0)
                    state['step'] += 1
                    n = state['step']
                    part, grad, m, v = p, p.grad, state['m'], state['v']
                else:
                    half = (0 if role == 'right' else 1) if ALT_STEP[0] % 2 == 0 else (1 if role == 'right' else 0)
                    mid = p.shape[0] // 2 if role == 'right' else p.shape[1] // 2
                    sel = (slice(half*mid, (half+1)*mid), slice(None)) if role == 'right' else (slice(None), slice(half*mid, (half+1)*mid))
                    if not state:
                        state.update(m=torch.zeros_like(p), v=torch.zeros_like(p), half_steps=[0, 0])
                    state['half_steps'][half] += 1
                    n = state['half_steps'][half]
                    part, grad = p[sel], p.grad[sel]
                    m, v = state['m'][sel], state['v'][sel]
                grad = grad.float()
                m.mul_(beta1).add_(grad, alpha=1-beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1-beta2)
                if wd:
                    part.mul_(1 - lr*wd)
                # AdamW with per-active-coordinate step-count bias correction.
                part.addcdiv_(m, v.div(1-beta2**n).sqrt().add_(eps),
                              value=-lr/(1-beta1**n))
        return loss


# ---------------------------------------------------------------------
# Gradient/optimizer CPU self-tests: run in preflight or before GPU jobs
# ---------------------------------------------------------------------
def algorithm_self_tests(methods=('altlora', 'split_altlora')):
    # Test only selected custom algorithms during preflight.
    chosen = set(methods)
    torch.manual_seed(19)
    x = torch.randn(3, 5)
    for method in ('altlora', 'split_altlora'):
        if method not in chosen: continue
        right = torch.randn(4, 5) * 0.03
        left = torch.randn(6, 4) * 0.03
        op = AltLoRABranch if method == 'altlora' else SplitAltLoRABranch
        for phase in (0, 1):
            rr = right.clone().requires_grad_()
            ll = left.clone().requires_grad_()
            xx = x.clone().requires_grad_()
            y = op.apply(xx, rr, ll, 2.0, phase)
            y.square().sum().backward()
            xr = x.clone().requires_grad_()
            rref = right.clone().requires_grad_()
            lref = left.clone().requires_grad_()
            ref = (xr @ rref.T @ lref.T)*2.0
            ref.square().sum().backward()
            assert torch.allclose(y, ref, atol=1e-6, rtol=1e-5)
            assert torch.allclose(xx.grad, xr.grad, atol=1e-5, rtol=1e-5)
            if method == 'altlora':
                if phase == 0:
                    assert torch.allclose(rr.grad, rref.grad, atol=1e-5, rtol=1e-5)
                    assert torch.count_nonzero(ll.grad) == 0
                else:
                    assert torch.allclose(ll.grad, lref.grad, atol=1e-5, rtol=1e-5)
                    assert torch.count_nonzero(rr.grad) == 0
            else:
                if phase == 0:
                    assert torch.allclose(rr.grad[:2], rref.grad[:2], atol=1e-5, rtol=1e-5)
                    assert torch.allclose(ll.grad[:,2:], lref.grad[:,2:], atol=1e-5, rtol=1e-5)
                    assert torch.count_nonzero(rr.grad[2:]) == 0
                    assert torch.count_nonzero(ll.grad[:,:2]) == 0
                else:
                    assert torch.allclose(rr.grad[2:], rref.grad[2:], atol=1e-5, rtol=1e-5)
                    assert torch.allclose(ll.grad[:,:2], lref.grad[:,:2], atol=1e-5, rtol=1e-5)
                    assert torch.count_nonzero(rr.grad[:2]) == 0
                    assert torch.count_nonzero(ll.grad[:,2:]) == 0
        # Verify optimizer will not modify any inactive factor/half incl. weight decay.
        CUSTOM_METHOD[0] = method
        ALT_STEP[0] = 0
        rr = right.detach().clone().requires_grad_()
        ll = left.detach().clone().requires_grad_()
        rr._alt_role = 'right'
        ll._alt_role = 'left'
        optim = AlternatingAdamW([rr, ll], lr=.01, weight_decay=.1)
        for phase in range(4):
            oldr = rr.detach().clone()
            oldl = ll.detach().clone()
            optim.zero_grad(set_to_none=True)
            ALT_STEP[0] = phase
            op.apply(x, rr, ll, 2.0, phase).square().sum().backward()
            optim.step()
            if method == 'altlora':
                if phase % 2 == 0:
                    assert torch.equal(ll.detach(), oldl)
                else:
                    assert torch.equal(rr.detach(), oldr)
            else:
                if phase % 2 == 0:
                    assert torch.equal(rr.detach()[2:], oldr[2:])
                    assert torch.equal(ll.detach()[:,:2], oldl[:,:2])
                else:
                    assert torch.equal(rr.detach()[:2], oldr[:2])
                    assert torch.equal(ll.detach()[:,2:], oldl[:,2:])
    tested = [m for m in ('altlora', 'split_altlora') if m in chosen]
    print('CPU forward/gradient/optimizer checks passed for selected algorithms:', tested)
    if not tested: print('No alternating methods selected; standard LoRA uses PEFT.')





def resolve_token_limits(c,dataset,context_limit):
    requested=c['dataset_token_limits'][dataset]
    prompt=int(requested['prompt']);answer=int(requested['answer'])
    if prompt<1 or answer<1:raise ValueError('Token limits must be positive')
    # Reserve answer and EOS first, then fit the formatted prompt into remaining space.
    answer=min(answer,context_limit-2)
    prompt=min(prompt,context_limit-answer-1)
    if min(prompt,answer)<1:raise ValueError('Model context too small')
    c.update(max_prompt_tokens=prompt,max_answer_tokens=answer,generation_new_tokens=answer)
    c['token_budget']={'dataset':dataset,'context_limit':context_limit,
        'requested_prompt':requested['prompt'],'requested_answer':requested['answer'],
        'effective_prompt':prompt,'effective_answer':answer,'generation_new_tokens':answer,
        'training_sequence_max':prompt+answer+1,
        'context_capped':prompt!=requested['prompt'] or answer!=requested['answer']}
    return c['token_budget']

def dataset_asset_key(c, key):
    return digest([c['dataset_catalog'][key], 'original_files_v1'])

def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def source_file_selection(names, spec):
    import fnmatch
    patterns=spec.get('source_patterns')
    if not patterns:
        raise ValueError('Set source_patterns in the dataset catalog to select original data files.')
    selected=sorted(x for x in names if any(fnmatch.fnmatchcase(x,p) for p in patterns))
    if not selected:
        raise ValueError(f'No source files matched {patterns}')
    formats={'.parquet':'parquet','.csv':'csv','.json':'json','.jsonl':'json'}
    loaders={formats.get(Path(x).suffix.lower()) for x in selected}
    if None in loaders or len(loaders)!=1:
        raise ValueError('Select source files of one supported format: CSV, JSON/JSONL or Parquet.')
    return selected, loaders.pop()

def prepare(c):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    import shutil
    api=HfApi();lockpath=ROOT/'inputs'/'asset_lock.json'
    lock=read(lockpath) if lockpath.exists() else {'models':{},'datasets':{}}
    for key in c['models']:
        spec=c['model_catalog'][key]; ident=digest(spec)
        if ident not in lock['models']:
            rev=api.model_info(spec['id'],revision=spec.get('revision','main')).sha
            dest=ROOT/'models'/key/rev
            snapshot_download(spec['id'],revision=rev,local_dir=dest,
                allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.jinja','README.md','LICENSE*'])
            lock['models'][ident]={'revision':rev,'path':str(dest.relative_to(ROOT)),'id':spec['id']};write(lockpath,lock)
    for key in c['datasets']:
        spec=c['dataset_catalog'][key];ident=dataset_asset_key(c,key)
        prior=lock['datasets'].get(ident)
        if prior and all(local_path(x['path']).is_file() and local_path(x['path']).stat().st_size==x['bytes'] for x in prior['files']):
            print(f'[READY] Original dataset files: {key}',flush=True)
            continue
        print(f'Downloading original dataset files: {key}',flush=True)
        if spec.get('local_files'):
            paths=[]
            for value in spec['local_files'].values():
                paths.extend(value if isinstance(value,list) else [value])
            paths=sorted(set(str(local_path(x)) for x in paths))
            revision=digest([(x,file_sha256(x)) for x in paths])
            names=[Path(x).name for x in paths]
            if len(set(names))!=len(names):raise ValueError('Local source basenames must be unique')
            _,loader=source_file_selection(names,{'source_patterns':['*']})
            sources=dict(zip(names,paths))
        else:
            revision=prior['revision'] if prior else api.dataset_info(spec['id'],revision=spec.get('revision','main')).sha
            names,loader=source_file_selection(api.list_repo_files(spec['id'],repo_type='dataset',revision=revision),spec)
            sources=None
        dest=ROOT/'inputs'/'datasets'/key/'original'/revision
        dest.mkdir(parents=True,exist_ok=True)
        entries=[]
        for name in names:
            if sources:
                path=dest/name
                shutil.copy2(sources[name],path)
            else:
                path=Path(hf_hub_download(spec['id'],filename=name,repo_type='dataset',revision=revision,local_dir=dest))
            entries.append({'source_name':name,'path':str(path.relative_to(ROOT)),
                            'bytes':path.stat().st_size,'sha256':file_sha256(path)})
        info={'id':spec.get('id',key),'revision':revision,'spec':spec,'format':loader,
              'storage':'original_files_v1','files':entries,'path':str(dest.relative_to(ROOT))}
        write(dest/'source_manifest.json',info)
        lock['datasets'][ident]=info;write(lockpath,lock)
        print(f'[OK] {key}: {len(entries)} original {loader} files',flush=True)
    return lock

def get_assets(c):
    p=ROOT/'inputs'/'asset_lock.json'
    if not p.exists():raise RuntimeError('Run Section 14 first')
    lock=read(p)
    for k in c['models']:lock['models'][digest(c['model_catalog'][k])]
    for key in c['datasets']:
        info=lock['datasets'].get(dataset_asset_key(c,key))
        if not info or not all(local_path(x['path']).is_file() for x in info['files']):
            raise RuntimeError(f'Run Section 14 to download original files for {key}')
    return lock

def load_run_splits(c,j,lock,run):
    from datasets import load_dataset
    spec=c['dataset_catalog'][j['dataset']]
    info=lock['datasets'][dataset_asset_key(c,j['dataset'])]
    paths=[str(local_path(x['path'])) for x in info['files']]
    # Parse originals only now. The library may create an Arrow processing cache;
    # original inputs remain unchanged, and no split dataset copies are written.
    table=load_dataset(info['format'], data_files={'train':paths},
                       cache_dir=str(ROOT/'cache'/'datasets'),split='train')
    required=[spec['prompt_field'],spec['answer_field']]
    if spec.get('context_field'):required.append(spec['context_field'])
    if any(x not in table.column_names for x in required):
        raise ValueError(f"Missing required columns for {j['dataset']}: {required}")
    rows=[];bad=0
    for i,r in enumerate(table):
        prompt=str(r.get(spec['prompt_field'],'') or '').strip()
        context=str(r.get(spec.get('context_field',''),'') or '').strip()
        answer=str(r.get(spec['answer_field'],'') or '').strip()
        if not prompt or not answer:bad+=1;continue
        prompt=spec.get('prefix','')+prompt
        if context:prompt+='\n\nContext:\n'+context
        rows.append({'id':f"{j['dataset']}:{i}",'instruction':str(r[spec['prompt_field']]),'context':context,
                     'prompt':prompt,'answer':answer,'task':spec.get('task','text')})
    ds={'name':j['dataset'],'rows':rows}
    splits=partition(ds,{'seed':j['seed']})
    manifest={'dataset':j['dataset'],'source_revision':info['revision'],
              'source_files':info['files'],'split_seed':j['seed'],
              'policy':'pooled_80_10_10','source_rows':len(table),'dropped_empty':bad,
              'rows':{k:len(v) for k,v in splits.items()},
              'membership_sha256':{k:hashlib.sha256('\n'.join(r['id'] for r in v).encode()).hexdigest() for k,v in splits.items()},
              'deduplication':ds['cross_split_duplicate_report']}
    write(run/'split_manifest.json',manifest)
    save_split_artifacts(splits,run)
    print(f"Loaded {j['dataset']} | split seed {j['seed']} | {manifest['rows']}",flush=True)
    return splits

def gpu_check(c):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Install the CUDA 12.8 PyTorch wheel and a compatible NVIDIA driver.')
    if torch.cuda.device_count()!=1:raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 support required')
    # A real kernel catches unsupported Blackwell builds early.
    a=torch.randn(128,128,device='cuda',dtype=torch.bfloat16);(a@a).sum().item();del a
    total=torch.cuda.get_device_properties(0).total_memory
    budget=min(total*c['memory_fraction'],total-c['headroom_gib']*2**30)
    torch.cuda.set_per_process_memory_fraction(budget/total)
    return {'gpu':torch.cuda.get_device_name(0),'capability':torch.cuda.get_device_capability(0),
            'torch':torch.__version__,'cuda':torch.version.cuda,'vram_gib':total/2**30,'allocator_budget_gib':budget/2**30}

def flat_token_ids(value):
    """Normalize tokenizer return types to a single list of integer IDs."""
    from collections.abc import Mapping
    from numbers import Integral
    if isinstance(value,Mapping):
        if 'input_ids' not in value:raise ValueError('Tokenizer returned no input_ids')
        value=value['input_ids']
    if hasattr(value,'tolist'):value=value.tolist()
    if isinstance(value,tuple):value=list(value)
    if not isinstance(value,list):raise TypeError(f'Unexpected token IDs: {type(value).__name__}')
    if value and isinstance(value[0],(list,tuple)):
        if len(value)!=1:raise ValueError('Expected one tokenized example, not a batch')
        value=list(value[0])
    if any(not isinstance(x,Integral) for x in value):raise TypeError('Token IDs must be integers')
    return [int(x) for x in value]

def prompt_ids(text,tok,c):
    def fmt(t):
        if tok.chat_template:return flat_token_ids(tok.apply_chat_template([{'role':'user','content':t}],tokenize=True,add_generation_prompt=True,return_dict=False,tokenizer_kwargs={'verbose':False}))
        return flat_token_ids(tok('User: '+t+'\nAssistant:',add_special_tokens=True,verbose=False))
    ids=fmt(text)
    if len(ids)<=c['max_prompt_tokens']:return ids,False
    raw=flat_token_ids(tok(text,add_special_tokens=False,verbose=False));lo,hi=0,len(raw);best=fmt('')
    if len(best)>c['max_prompt_tokens']:raise ValueError('Prompt budget too small for chat template')
    while lo<=hi:
        mid=(lo+hi)//2;candidate=fmt(tok.decode(raw[:mid],skip_special_tokens=True))
        if len(candidate)<=c['max_prompt_tokens']:best=candidate;lo=mid+1
        else:hi=mid-1
    return best,True

def token_data(rows,tok,c):
    out=[];report={'prompt_truncated':0,'answer_truncated':0,'rows':len(rows)}
    for r in rows:
        p,tr=prompt_ids(r['prompt'],tok,c);a=flat_token_ids(tok(r['answer'],add_special_tokens=False,verbose=False))
        if not a:raise ValueError('Empty target tokenization')
        report['prompt_truncated']+=int(tr);report['answer_truncated']+=int(len(a)>c['max_answer_tokens'])
        # Do not teach EOS at an artificially clipped answer boundary.
        a=a[:c['max_answer_tokens']] if len(a)>c['max_answer_tokens'] else a+[tok.eos_token_id]
        if len(p+a)>c['max_prompt_tokens']+c['max_answer_tokens']+1:
            raise ValueError('Tokenized example exceeds configured budget')
        out.append({'input_ids':p+a,'labels':[-100]*len(p)+a})
    return out,report

def collate(rows,pad):
    import torch
    n=max(len(r['input_ids']) for r in rows)
    return {'input_ids':torch.tensor([r['input_ids']+[pad]*(n-len(r['input_ids'])) for r in rows],device='cuda'),
            'labels':torch.tensor([r['labels']+[-100]*(n-len(r['labels'])) for r in rows],device='cuda'),
            'attention_mask':torch.tensor([[1]*len(r['input_ids'])+[0]*(n-len(r['input_ids'])) for r in rows],device='cuda')}

def load_model(c,j,lock):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig,set_seed
    from peft import get_peft_model,LoraConfig,prepare_model_for_kbit_training
    import algorithms as alg
    set_seed(j['seed']);torch.set_num_threads(c.get('cpu_threads',8))
    spec=c['method_catalog'][j['method']];kind=spec['algorithm'];quant=spec.get('quantized',False)
    path=local_path(lock['models'][digest(c['model_catalog'][j['model']])]['path'])
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    if tok.eos_token_id is None:raise ValueError('Tokenizer must define EOS')
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    kw=dict(torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True,trust_remote_code=False)
    if quant:kw.update(device_map={'':0},quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16))
    model=AutoModelForCausalLM.from_pretrained(path,**kw)
    if quant and kind!='base':model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    if kind in ['lora','altlora','split_altlora']:
        targets=spec.get('targets',['q_proj','k_proj','v_proj','o_proj'])
        names=[n for n,_ in model.named_modules()]
        if any(not any(n.endswith(t) for n in names) for t in targets):raise ValueError('Model lacks selected target modules')
        model=get_peft_model(model,LoraConfig(r=spec['rank'],lora_alpha=spec['alpha'],lora_dropout=spec['dropout'],target_modules=targets,bias='none',task_type='CAUSAL_LM'))
        for p in model.parameters():
            if p.requires_grad:p.data=p.data.float()
    elif kind=='full':model=model.float()
    if not quant:model=model.to('cuda')
    if kind in ['altlora','split_altlora']:alg.configure_alternating(model,kind)
    if kind!='base':
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        if hasattr(model,'enable_input_require_grads'):model.enable_input_require_grads()
    limits=[getattr(model.config,'max_position_embeddings',None),getattr(tok,'model_max_length',None)]
    limits=[int(x) for x in limits if isinstance(x,int) and 0<x<10**8]
    if not limits:raise ValueError('Cannot establish model context limit')
    context_limit=min(limits)
    resolve_token_limits(c,j['dataset'],context_limit)
    required=max(c['max_prompt_tokens']+c['max_answer_tokens']+1,
                 c['max_prompt_tokens']+c['generation_new_tokens'])
    if required>context_limit:
        raise ValueError(f'Configured sequence budget {required} exceeds model context {context_limit}')
    print(f'[TOKENS] prompt <= {c["max_prompt_tokens"]}, answer <= {c["max_answer_tokens"]} + EOS; model context {context_limit}',flush=True)
    model.config.use_cache=False
    params=[p for p in model.parameters() if p.requires_grad]
    if kind=='base':opt=None
    elif kind in ['altlora','split_altlora']:opt=alg.AlternatingAdamW(params,lr=spec['lr'],weight_decay=spec.get('weight_decay',0))
    else:opt=torch.optim.AdamW(params,lr=spec['lr'],weight_decay=spec.get('weight_decay',0),foreach=False)
    check_model_state(model, all_parameters=True)
    return model,tok,opt



def probe(c,j,lock,micro):
    import torch
    import algorithms as alg
    gpu=gpu_check(c);model,tok,opt=load_model(c,j,lock)
    token_data([{'prompt':'Tokenizer preflight check.','answer':'OK'}],tok,c)
    length=c['max_prompt_tokens']+c['max_answer_tokens']+1
    ids=torch.full((micro,length),tok.eos_token_id,device='cuda',dtype=torch.long)
    labels=ids.clone();labels[:,:c['max_prompt_tokens']]=-100
    model.train();torch.set_grad_enabled(opt is not None);torch.cuda.reset_peak_memory_stats()
    # Both alternating phases, optimizer moment allocation, and an evaluation pass.
    for step in range(2):
        alg.ALT_STEP[0]=step
        for accumulation_step in range(32//micro if opt else 1):
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(input_ids=ids,attention_mask=torch.ones_like(ids),labels=labels).loss
            DIAGNOSTIC_CONTEXT.update(stage='memory_probe',phase=step,micro_batch=micro,accumulation_step=accumulation_step)
            require_finite(loss,'probe loss')
            if opt:(loss/(32//micro)).backward()
            del loss
        if opt:
            check_model_state(model,opt,gradients=True)
            opt.step()
            check_model_state(model,opt)
            opt.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        loss=model(input_ids=ids[:1],attention_mask=torch.ones_like(ids[:1]),labels=labels[:1]).loss
        require_finite(loss,'probe evaluation loss')
        del loss
        model.generate(input_ids=ids[:1,:c['max_prompt_tokens']],attention_mask=torch.ones_like(ids[:1,:c['max_prompt_tokens']]),
                       max_new_tokens=c['generation_new_tokens'],min_new_tokens=c['generation_new_tokens'],do_sample=False,
                       use_cache=True,pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    free,total=torch.cuda.mem_get_info()
    return {**gpu,'status':'success','micro_batch':micro,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,
            'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'free_gib':free/2**30}



def generate_eval_batches(model,tok,rows,c,label):
    import torch
    import gc
    tqdm = WorkerProgress
    batch_size=max(1,int(c.get('generation_batch_size',128)))
    position=0
    bar=tqdm(total=len(rows),desc=label+' generation',unit='example',leave=False,dynamic_ncols=True)
    try:
        while position<len(rows):
            batch=rows[position:position+batch_size]
            prompts=[prompt_ids(r['prompt'],tok,c)[0] for r in batch]
            width=max(map(len,prompts))
            inp=mask=output=None
            try:
                # Decoder-only generation uses LEFT padding and an explicit mask.
                inp=torch.tensor([[tok.pad_token_id]*(width-len(x))+x for x in prompts],device='cuda')
                mask=torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in prompts],device='cuda')
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    output=model.generate(input_ids=inp,attention_mask=mask,
                        max_new_tokens=c['generation_new_tokens'],do_sample=False,
                        num_beams=1,use_cache=True,pad_token_id=tok.pad_token_id)
                generated=output[:,width:].detach().cpu().tolist()
            except torch.cuda.OutOfMemoryError:
                if batch_size==1:raise
                batch_size=max(1,batch_size//2)
                print(f'[EVAL OOM] Retrying same examples with generation batch {batch_size}',flush=True)
                generated=None
            finally:
                del inp,mask,output
            if generated is None:
                gc.collect();torch.cuda.empty_cache();continue
            eos=getattr(model.generation_config,'eos_token_id',tok.eos_token_id)
            eos=set(eos if isinstance(eos,(list,tuple)) else [eos])
            for row,ids in zip(batch,generated):
                for i,t in enumerate(ids):
                    if t in eos:ids=ids[:i+1];break
                yield row,ids
                bar.update(1)
            position+=len(batch)
            bar.set_postfix(batch=batch_size)
    finally:
        bar.close()

def evaluate_impl(model,tok,rows,data,c,run,label,identity):
    import torch
    tqdm = WorkerProgress
    DIAGNOSTIC_CONTEXT.clear();DIAGNOSTIC_CONTEXT.update(stage='test_evaluation')
    model.eval();nll=0.;nt=0
    run.mkdir(parents=True,exist_ok=True)
    # Evaluation starts at 128; OOM retries halve the batch.
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        position=0;loss_batch=128
        bar=tqdm(total=len(data),desc=label+' loss',unit='example',leave=False,dynamic_ncols=True)
        try:
            while position<len(data):
                batch=data[position:position+loss_batch];b=loss=None
                try:
                    b=collate(batch,tok.pad_token_id)
                    count=int((b['labels'][:,1:]!=-100).sum())
                    loss=model(**b).loss;require_finite(loss,'test loss')
                    value=float(loss)
                except torch.cuda.OutOfMemoryError:
                    if loss_batch==1:raise
                    loss_batch=max(1,loss_batch//2)
                    print(f'[LOSS OOM] Retrying with batch {loss_batch}',flush=True)
                    value=None
                finally:
                    del b,loss
                if value is None:
                    import gc
                    gc.collect();torch.cuda.empty_cache();continue
                nll+=value*count;nt+=count;position+=len(batch);bar.update(len(batch))
                bar.set_postfix(batch=loss_batch)
        finally:bar.close()
    metrics={'test_loss':nll/nt,'test_perplexity':math.exp(min(nll/nt,80)),'test_tokens':nt}
    cap=c.get('generation_eval_limit'); chosen=rows if cap is None else random.Random(c['split_seed']).sample(rows,min(cap,len(rows)))
    sums={'normalized_exact':0.,'token_f1':0.,'rouge_l_f1':0.};numeric=0.;numeric_n=0;tokens=0;t0=time.perf_counter()
    with (run/'predictions.jsonl').open('w',encoding='utf-8') as f:
        for tokens_index,(r,generated) in enumerate(generate_eval_batches(model,tok,chosen,c,label)):
            tokens+=len(generated);pred=tok.decode(generated,skip_special_tokens=True)
            scores={'normalized_exact':float(normalize_text(pred)==normalize_text(r['answer'])),
                    'token_f1':token_f1(pred,r['answer']),'rouge_l_f1':rouge_l_f1(pred,r['answer'])}
            for k,v in scores.items():sums[k]+=v
            if r['task']=='math' and numeric_final(r['answer']) is not None:
                # Invalid/no-number model outputs count as WRONG, not excluded.
                gold=numeric_final(r['answer']);guess=numeric_final(pred)
                scores['numeric_exact']=int(guess is not None and math.isclose(guess,gold,rel_tol=1e-6,abs_tol=1e-6));numeric+=scores['numeric_exact'];numeric_n+=1
            used_ids,truncated=prompt_ids(r['prompt'],tok,c)
            record={**identity,'example_id':r['id'],
                    'instruction':r.get('instruction',r['prompt']),'context':r.get('context',''),
                    'prompt':r['prompt'],'expected_answer':r['answer'],
                    'model_input_text':tok.decode(used_ids,skip_special_tokens=False),
                    'model_input_token_ids':used_ids,'prompt_truncated':truncated,
                    'generated_answer':pred,'generated_token_count':len(generated),
                    'test_index':tokens_index,'source_row_id':r['id'],'raw_gold_output':r['answer'],
                    'gold_answer':numeric_final(r['answer']) if 'numeric_exact' in scores else normalize_text(r['answer']),
                    'raw_output':pred,'prediction':numeric_final(pred) if 'numeric_exact' in scores else normalize_text(pred),
                    'correct':scores.get('numeric_exact',scores['normalized_exact']),
                    'evaluation_status':'success',**scores}
            f.write(json.dumps(record,ensure_ascii=False)+'\n')
    metrics.update({k:v/len(chosen) for k,v in sums.items()});metrics.update(generation_examples=len(chosen),generation_seconds=time.perf_counter()-t0,generated_tokens=tokens,numeric_exact=numeric/numeric_n if numeric_n else None)
    write(run/'metrics.json',{**identity,**metrics})
    return metrics



def evaluate(model,tok,rows,data,c,run,label,identity):
    run.mkdir(parents=True,exist_ok=True)
    monitor=GPUMemoryMonitor(run/'gpu_memory_samples.jsonl',c['memory_sample_interval_seconds']).start()
    status='failed';error=''
    try:
        metrics=evaluate_impl(model,tok,rows,data,c,run,label,identity)
        status='success'
    except Exception as exc:
        error=repr(exc);raise
    finally:
        usage=monitor.stop();write(run/'gpu_usage.json',usage)
        write(run/'evaluation_status.json',{'status':status,'error':error})
    count=0;correct=0;prompt_tokens=0
    with (run/'predictions.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line);count+=1;correct+=r['correct'];prompt_tokens+=len(r['model_input_token_ids'])
    metrics.update(evaluation_status=status,evaluation_error=error,evaluation_gpu_count=1,
        test_examples=count,correct_test_examples=correct,accuracy_percent=100*correct/count if count else None,
        evaluation_seconds=usage['seconds'],evaluation_peak_allocated_gb=usage['peak_allocated_gib'],
        evaluation_peak_reserved_gb=usage['peak_reserved_gib'],
        evaluation_average_allocated_gib=usage['average_allocated_gib'],
        evaluation_average_reserved_gib=usage['average_reserved_gib'],
        test_prompt_tokens=prompt_tokens,test_generated_tokens=metrics['generated_tokens'],
        accuracy_definition='numeric exact for math rows with parseable gold; normalized exact otherwise')
    write(run/'metrics.json',{**identity,**metrics})
    write(run/('evaluation_'+identity['method']+'.json'),{**identity,**metrics})
    (run/'evaluation.log').write_text(json.dumps({'status':status,'seconds':usage['seconds']})+'\n',encoding='utf-8')
    return metrics


def save_best_checkpoint(model,tok,run,epoch,val_loss,step,checkpoint_name='best_checkpoint'):
    """Keep exact trainable tensors, including both alternating factors."""
    import torch
    folder=run/checkpoint_name
    folder.mkdir(parents=True,exist_ok=True)
    model.save_pretrained(folder,safe_serialization=True)
    tok.save_pretrained(folder)
    state={name:p.detach().cpu().clone() for name,p in model.named_parameters() if p.requires_grad}
    if not state:raise RuntimeError('No trainable parameters to checkpoint')
    torch.save(state,folder/'trainable_state.pt')
    write(folder/'selection.json',{'epoch':epoch,'validation_loss':val_loss,
          'optimizer_step':step,'criterion':'minimum validation loss; earliest epoch wins ties' if checkpoint_name=='best_checkpoint' else 'final completed epoch',
          'note':'Evaluation checkpoint; optimizer state is not saved.'})


def restore_best_checkpoint(model,run,checkpoint_name='best_checkpoint'):
    import torch
    state=torch.load(run/checkpoint_name/'trainable_state.pt',map_location='cpu',weights_only=True)
    parameters={name:p for name,p in model.named_parameters() if p.requires_grad}
    if set(state)!=set(parameters):raise RuntimeError('Best-checkpoint parameter names do not match model')
    with torch.no_grad():
        for name,p in parameters.items():
            if state[name].shape!=p.shape:raise RuntimeError('Checkpoint shape mismatch: '+name)
            p.copy_(state[name].to(device=p.device,dtype=p.dtype))
    model.eval()


def train(c,j,lock,micro,run):
    import torch
    tqdm = WorkerProgress
    import algorithms as alg
    c=dict(c);c['split_seed']=j['seed']
    splits=load_run_splits(c,j,lock,run)
    gpu=gpu_check(c);model,tok,opt=load_model(c,j,lock)
    write(run/'token_budget.json',c['token_budget'])
    write(run/'model_reference.json',{'model':j['model'],'method':j['method'],
        'base_model':lock['models'][digest(c['model_catalog'][j['model']])],
        'adapter_spec':c['method_catalog'][j['method']],
        'note':'Load base model plus saved adapter; custom alternating methods require this notebook implementation.'})
    with (run/'test_examples.jsonl').open('w',encoding='utf-8') as f:
        for row in splits['test']:
            f.write(json.dumps({'dataset':j['dataset'],'split_seed':j['seed'],'example_id':row['id'],
                'instruction':row.get('instruction',row['prompt']),'context':row.get('context',''),
                'prompt':row['prompt'],'expected_answer':row['answer']},ensure_ascii=False)+'\n')
    data={};reports={}
    is_base=c['method_catalog'][j['method']]['algorithm']=='base'
    parts=['test'] if is_base else ['train','val','test']
    print('[BASE] Evaluation only: no optimizer, backward pass or parameter updates.' if is_base else '[TRAIN] Preparing training, validation and test tokens.',flush=True)
    for k in parts:data[k],reports[k]=token_data(splits[k],tok,c)
    write(run/'tokenization_report.json',reports)
    spec=c['method_catalog'][j['method']];kind=spec['algorithm'];accum=c['effective_batch']//micro
    label=f"{j['model']} | {j['method']} | {j['dataset']} | seed {j['seed']}"
    step=0;history=[];start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    total_steps=0 if is_base else math.ceil(len(data['train'])/c['effective_batch'])*c['epochs']
    warmup=max(1,round(total_steps*c['warmup_ratio']))
    best_val_loss=float('inf');best_epoch=None
    activity=parameter_activity(model,kind);periods=[];epoch_summaries=[]
    c['_micro_batch']=micro;c['_train_examples']=0 if is_base else len(data['train'])
    if opt:
        for epoch in range(c['epochs']):
            model.train();order=list(range(len(data['train'])));random.Random(j['seed']+epoch).shuffle(order)
            batches=math.ceil(len(order)/micro);bar=tqdm(total=batches,desc=label+f" | epoch {epoch+1}/{c['epochs']}",unit='batch',leave=False,dynamic_ncols=True,mininterval=.25)
            epoch_start_step=step
            monitor=GPUMemoryMonitor(run/f'epoch_{epoch+1}_gpu_memory.jsonl',c['memory_sample_interval_seconds']).start()
            try:
                for start_idx in range(0,len(order),c['effective_batch']):
                    indices=order[start_idx:start_idx+c['effective_batch']];alg.ALT_STEP[0]=step;opt.zero_grad(set_to_none=True)
                    # Normalize over ALL target tokens in this effective batch, independent of microbatch size.
                    target_count=sum(sum(t!=-100 for t in data['train'][i]['labels'][1:]) for i in indices)
                    total_loss=0.
                    for bstart in range(0,len(indices),micro):
                        b=collate([data['train'][i] for i in indices[bstart:bstart+micro]],tok.pad_token_id)
                        n=int((b['labels'][:,1:]!=-100).sum())
                        with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(**b).loss
                        DIAGNOSTIC_CONTEXT.update(stage='training',epoch=epoch+1,optimizer_step=step+1,batch_indices=indices[bstart:bstart+micro])
                        require_finite(loss,'training loss')
                        (loss*(n/target_count)).backward();total_loss+=float(loss.detach())*n
                        if not math.isfinite(float(loss.detach())):raise FloatingPointError('Non-finite training loss')
                        bar.update(1);bar.set_postfix(batch=f'{bar.n}/{batches}',loss=f'{float(loss):.4f}',step=step+1)
                    lr=spec['lr']*min(1.,(step+1)/warmup)
                    if step>=warmup:lr=spec['lr']*.5*(1+math.cos(math.pi*(step-warmup)/max(1,total_steps-warmup)))
                    for g in opt.param_groups:g['lr']=lr
                    check_model_state(model,opt,gradients=True)
                    grad_norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],c['max_grad_norm'],error_if_nonfinite=True)
                    require_finite(grad_norm,'gradient norm')
                    opt.step()
                    check_model_state(model,opt)
                    step+=1
                    row={'epoch':epoch+1,'optimizer_step':step,'batch':bar.n,'batches_in_epoch':batches,'loss':total_loss/target_count,'target_tokens':target_count,'lr':lr,'seconds':time.perf_counter()-start}
                    history.append(row)
                    with (run/'training_history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
            finally:
                bar.close()
                epoch_memory=monitor.stop();periods.append(epoch_memory)
                write(run/f'epoch_{epoch+1}_gpu_usage.json',epoch_memory)
            # Validation is fully held out and never used as training data.
            DIAGNOSTIC_CONTEXT.clear();DIAGNOSTIC_CONTEXT.update(stage='validation',epoch=epoch+1)
            model.eval();vsum=0.;vcount=0
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                for r in tqdm(data['val'],desc=label+f' | epoch {epoch+1} validation',leave=False,dynamic_ncols=True):
                    b=collate([r],tok.pad_token_id);n=int((b['labels'][:,1:]!=-100).sum());vloss=model(**b).loss;require_finite(vloss,'validation loss');vsum+=float(vloss)*n;vcount+=n
            check_model_state(model,opt)
            val_loss=vsum/vcount
            require_finite(val_loss,'epoch validation loss')
            if val_loss<best_val_loss:
                save_best_checkpoint(model,tok,run,epoch+1,val_loss,step)
                best_val_loss=val_loss;best_epoch=epoch+1
            if c['save_adapters']:
                model.save_pretrained(run/'last_good_epoch',safe_serialization=True)
                tok.save_pretrained(run/'last_good_epoch')
                write(run/'last_good_epoch'/'progress.json',{'epoch':epoch+1,'step':step,'note':'adapter diagnostic snapshot; not an optimizer resume checkpoint'})
            epoch_summary={'epoch':epoch+1,'val_loss':val_loss,'optimizer_step':step,
                **update_counts(epoch_start_step,step,activity),**epoch_memory}
            epoch_summaries.append(epoch_summary)
            write(run/f'epoch_{epoch+1}.json',epoch_summary)
            csv_write(run/'epoch_summary.csv',epoch_summaries)
            write(run/'progress.json',{'phase':'training','epoch':epoch+1,'epochs':c['epochs'],'optimizer_step':step})
            tqdm.write(f'{label} | epoch {epoch+1}/{c["epochs"]} complete | validation loss {vsum/vcount:.4f}')
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    peak=max((x['peak_allocated_gib'] for x in periods),default=0.)
    if opt:
        save_best_checkpoint(model,tok,run,c['epochs'],val_loss,step,'last_checkpoint')
    csv_write(run/'training_history.csv',history)
    training_report=save_training_reports(run,j,c,activity,periods,epoch_summaries,history,step)
    checkpoint_metrics={}
    if opt:
        if best_epoch is None:raise RuntimeError('No valid best checkpoint was saved')
        write(run/'checkpoint_selection.json',{'best_epoch':best_epoch,'best_validation_loss':best_val_loss,
              'last_epoch':c['epochs'],'last_validation_loss':val_loss,
              'evaluation_checkpoints':['best','last'],'selection_split':'validation'})
        print('__LORA_TRAINING_COMPLETE__'+label+f' | best epoch {best_epoch}, validation loss {best_val_loss:.4f}',flush=True)
        # Explicitly reload each saved checkpoint before testing; both use identical rows and settings.
        for checkpoint,folder,selected_epoch,selected_loss in [
            ('last','last_checkpoint',c['epochs'],val_loss),
            ('best','best_checkpoint',best_epoch,best_val_loss)]:
            restore_best_checkpoint(model,run,folder)
            check_model_state(model)
            identity={**j,'checkpoint':checkpoint,'checkpoint_epoch':selected_epoch,
                      'checkpoint_validation_loss':selected_loss}
            checkpoint_metrics[checkpoint]=evaluate(model,tok,splits['test'],data['test'],c,
                run/'evaluation'/checkpoint,label+' | '+checkpoint,identity)
            checkpoint_metrics[checkpoint].update(checkpoint_epoch=selected_epoch,checkpoint_validation_loss=selected_loss)
    else:
        identity={**j,'checkpoint':'base','checkpoint_epoch':None,'checkpoint_validation_loss':None}
        checkpoint_metrics['base']=evaluate(model,tok,splits['test'],data['test'],c,
            run/'evaluation'/'base',label,identity)
    write(run/'progress.json',{'phase':'complete','current':1,'total':1})
    print('[EVALUATION COMPLETED] '+label,flush=True)
    return {**j,**gpu,**training_report,'status':'success','micro_batch':micro,'gradient_accumulation':accum,'effective_batch':c['effective_batch'],
            'best_epoch':best_epoch,'best_validation_loss':best_val_loss if opt else None,
            'evaluation_checkpoints':list(checkpoint_metrics),'checkpoint_metrics':checkpoint_metrics,
            'token_budget':c['token_budget'],
            'precision':'NF4/BF16' if spec.get('quantized') else 'BF16','training_and_validation_seconds':elapsed,
            'training_peak_allocated_gib':peak,'optimizer_steps':step,'train_examples':0 if is_base else len(data['train']),
            'trainable_parameters':activity['trainable_parameters']}

def child(c,j,lock,micro,out,mode):
    out.mkdir(parents=True,exist_ok=True)
    try:
        result=probe(c,j,lock,micro) if mode=='probe' else train(c,j,lock,micro,out)
        for key,value in result.items():
            if isinstance(value,float):require_finite(value,'result '+key)
        write(out/'result.json',result);return 0
    except Exception as exc:
        import torch
        oom=isinstance(exc,torch.cuda.OutOfMemoryError) or 'out of memory' in str(exc).lower()
        write(out/'result.json',{**j,'status':'oom' if oom else ('numerical_failure' if isinstance(exc,NumericalFailure) else 'failed'),'diagnostic_context':DIAGNOSTIC_CONTEXT,'error':traceback.format_exc()})
        write(out/'progress.json',{'phase':'failed','error':str(exc)})
        if not oom:traceback.print_exc()
        return 42 if oom else 1



def launch(config,j,micro,out,mode):
    notebook = Path(os.environ['LORA_NOTEBOOK_PATH'])
    bootstrap = """
import sys,json,types
payload=json.load(open(sys.argv[1],encoding='utf-8'))
print('[WORKER] Started',flush=True)
nb=json.load(open(payload['notebook'],encoding='utf-8'))
module=types.ModuleType('notebook_worker')
sys.modules['notebook_worker']=module
for cell in nb['cells']:
    if cell['cell_type']=='code' and 'worker' in cell.get('metadata',{}).get('tags',[]):
        exec(compile(''.join(cell['source']),payload['notebook'],'exec'),module.__dict__)
c=module.validate(payload['config'])
raise SystemExit(module.child(c,payload['job'],module.get_assets(c),payload['micro'],module.Path(payload['out']),payload['mode']))
"""
    payload={'notebook':str(notebook),'config':config,'job':j,'micro':micro,'out':str(out),'mode':mode}
    out.mkdir(parents=True,exist_ok=True)
    result_path=out/'result.json'
    result_path.unlink(missing_ok=True)
    payload_path=out/'worker_payload.json'
    write(payload_path,payload)
    env=dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
    log_path=out/'worker.log'
    # Rate-limit at the notebook boundary, even if worker output arrives in a burst.
    from IPython.display import display, HTML
    from html import escape
    import time as display_time
    display_lines=[f'[START] {mode} | {j} | log: {log_path}']
    trial_handle=display(HTML(''),display_id=True)
    last_render=float('-inf')
    progress_html=''
    def render_trial(force=False):
        nonlocal last_render
        now=display_time.monotonic()
        if force or now-last_render>=5.0:
            trial_handle.update(HTML(progress_html+'<pre style="max-height:240px;overflow:auto">'+
                                     escape('\n'.join(display_lines[-30:]))+'</pre>'))
            last_render=now
    def show_trial(line,force=False):
        display_lines.extend(line.rstrip().splitlines())
        del display_lines[:-30]
        render_trial(force)
    render_trial(True)
    process=subprocess.Popen([sys.executable,'-u','-c',bootstrap,str(payload_path)],
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
        text=True,encoding='utf-8',errors='replace',bufsize=1,env=env)
    tail=[]
    try:
        with log_path.open('w',encoding='utf-8') as log:
            for line in process.stdout:
                log.write(line);log.flush()
                if line.startswith('__LORA_PROGRESS__'):
                    event=json.loads(line[len('__LORA_PROGRESS__'):])
                    if event['closed']:
                        progress_html=''
                    else:
                        total=max(1,event['total']);value=min(event['n'],total)
                        progress_html=f"<div>{escape(event['desc'])}: {value}/{event['total']}<br><progress value='{value}' max='{total}' style='width:95%'></progress></div>"
                    render_trial(force=event['closed'])
                elif line.startswith('__LORA_TRAINING_COMPLETE__'):
                    # Keep only the final training statement; evaluation continues separately.
                    display_lines[:]=[x for x in display_lines
                                      if not (' | epoch ' in x and ' complete | validation loss ' in x)]
                    progress_html=''
                    render_trial(True)
                    print(line[len('__LORA_TRAINING_COMPLETE__'):].strip()+' | training completed',flush=True)
                elif 'it/s]' not in line and 's/it]' not in line and '%|' not in line:
                    show_trial(line)
                tail.append(line);tail=tail[-80:]
        rc=process.wait()
    except BaseException:
        show_trial('[INTERRUPTED] Trial stopped; see worker.log.',True)
        process.terminate()
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill();process.wait()
        raise
    finally:
        process.stdout.close()
        progress_html=''
        render_trial(True)
    result=read(result_path) if result_path.exists() else {
        **j,'status':'failed','error':'Worker exited without a result.\n'+''.join(tail)}
    if rc not in (0,42):
        result['status']='failed' if result.get('status')=='success' else result.get('status','failed')
        result.setdefault('error','Worker returned nonzero exit code.\n'+''.join(tail))
    if rc==0 and result.get('status')!='success':rc=1
    result['worker_exit_code']=rc
    result['worker_log']=str(log_path)
    write(result_path,result)
    show_trial(f"[END] {mode} | status={result.get('status')} | exit={rc}",True)
    if rc==0 and result.get('status')=='success':
        trial_handle.update(HTML(''))
    elif rc not in (0,42):
        show_trial(result.get('error','Unknown worker failure'),True)
    if mode!='probe':
        import shutil
        shutil.copyfile(log_path,out/(j['method']+'_training.log'))
    return rc,result


def summarize(base):
    import pandas as pd
    for name in ['summary_by_seed.csv','paired_method_differences.csv']:
        (base/name).unlink(missing_ok=True)
    rows=[]
    for p in base.glob('*/result.json'):
        result=read(p)
        evaluations=result.pop('checkpoint_metrics',{})
        if result.get('status')=='success' and evaluations:
            for checkpoint,metrics in evaluations.items():rows.append({**result,'checkpoint':checkpoint,**metrics})
        else:rows.append({**result,'checkpoint':'not_evaluated'})
    frame=pd.DataFrame(rows)
    if frame.empty:return
    frame.to_csv(base/'results.csv',index=False)
    frame.to_csv(base/'benchmark_summary.csv',index=False)
    frame.drop_duplicates(['model','dataset','method','seed']).to_csv(base/'training_gpu_usage.csv',index=False)
    good=frame[frame.status=='success'].copy()
    metrics=[x for x in ['test_loss','test_perplexity','normalized_exact','token_f1','rouge_l_f1','numeric_exact','training_and_validation_seconds','training_peak_allocated_gib'] if x in good]
    for metric in metrics:good[metric]=pd.to_numeric(good[metric],errors='coerce')
    if len(good):
        agg=good.groupby(['model','dataset','method','checkpoint'])[metrics].agg(['mean','std','count']);agg.to_csv(base/'summary_by_seed.csv')
        # Paired method differences use only matching seeds; never pool unrelated datasets/models.
        pairs=[]
        for (model,dataset,checkpoint),group in good.groupby(['model','dataset','checkpoint']):
            for a,b in itertools.combinations(sorted(group.method.unique()),2):
                joined=group[group.method==a].merge(group[group.method==b],on='seed',suffixes=('_a','_b'))
                for metric in metrics:
                    delta=(joined[metric+'_a']-joined[metric+'_b']).dropna()
                    if len(delta):pairs.append({'model':model,'dataset':dataset,'checkpoint':checkpoint,'method_a':a,'method_b':b,'metric':metric,'paired_seeds':len(delta),'mean_a_minus_b':delta.mean(),'std_a_minus_b':delta.std()})
        csv_write(base/'paired_method_differences.csv',pairs)
    return frame

def run_all(c,config,models_to_run=None):
    active_models=list(c['models'] if models_to_run is None else models_to_run)
    if not active_models or any(m not in c['models'] for m in active_models):
        raise ValueError("Requested model must be in the model catalog selection.")
    lock=get_assets(c)
    # Source/config/asset versions are part of run identity, preventing stale-result reuse.
    saved_nb=read(Path(os.environ['LORA_NOTEBOOK_PATH']))
    if any('split_seed' not in job for job in plan(c)):
        raise RuntimeError('Stale notebook definitions: restart kernel and run all sections in order.')
    code_hash=digest([''.join(cell['source']) for cell in saved_nb['cells'] if 'worker' in cell.get('metadata',{}).get('tags',[])])
    selected={'models':{k:lock['models'][digest(c['model_catalog'][k])] for k in c['models']},
              'datasets':{k:lock['datasets'][dataset_asset_key(c,k)] for k in c['datasets']}}
    base=ROOT/'outputs'/('experiment_'+digest([c,selected,code_hash]));base.mkdir(parents=True,exist_ok=True)
    write_reproducibility_bundle(base,c,selected,saved_nb)
    write(base/'config.json',c);write(base/'assets.json',selected);write(ROOT/'outputs'/'latest_run.json',{'path':str(base.relative_to(ROOT))})
    write(base/'environment.json',{'python':sys.version,'packages':subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),'code_hash':code_hash})
    jobs=plan(c);csv_write(base/'run_plan.csv',[{**j,'folder_name':job_folder_name(j)} for j in jobs])
    import algorithms
    algorithms.algorithm_self_tests([c['method_catalog'][m]['algorithm'] for m in c['methods']])
    for model,dataset in itertools.product(active_models,c['datasets']):
        group=[j for j in jobs if j['model']==model and j['dataset']==dataset]
        if all((base/job_folder_name(j)/'result.json').exists() and
               read(base/job_folder_name(j)/'result.json').get('status')=='success' for j in group):
            print(f'{model}/{dataset}: all runs already completed; skipped.',flush=True)
            continue
        training=[j for j in group if c['method_catalog'][j['method']]['algorithm']!='base']
        geometry=base/('geometry_'+digest([model,dataset])+'.json')
        # Descending fixed-effective-batch trials: 32x1,16x2,...,1x32.
        accepted=[1,2,4,8,16,32] if training else [1]
        if geometry.exists():accepted=read(geometry)['accepted']
        for micro in reversed(accepted):
            print(f'Memory trial: {model}/{dataset}: microbatch={micro}, accumulation={32//micro}',flush=True)
            passed=True;fatal=False
            for j in training:
                rc,result=launch(config,j,micro,base/job_folder_name(j)/f'probe_{micro}','probe')
                if rc or result.get('free_gib',0)<c['headroom_gib']:passed=False
                if rc not in (0,42):
                    raise RuntimeError(f"Memory trial failed: {result.get('error')} | log: {result.get('worker_log')}")
                if not passed:break  # Try the next smaller batch immediately.
            if not passed:
                for j in group:write(base/job_folder_name(j)/'result.json',{**j,'status':'failed' if fatal or micro==1 else 'memory_trial_pending',
                    'error':'Non-memory probe error' if fatal else f'Memory trial failed at microbatch {micro}'})
                summarize(base)
                if fatal:break
                continue
            # Persist the group size before running. A restart never mixes batch sizes.
            write(geometry,{'model':model,'dataset':dataset,'accepted':[n for n in accepted if n<=micro],
                            'selected_micro_batch':micro,'gradient_accumulation':c['effective_batch']//micro})
            for j in group:
                result_path=base/job_folder_name(j)/'result.json'
                if result_path.exists():
                    old=read(result_path)
                    if old.get('micro_batch')!=micro:result_path.unlink()
            summarize(base)
            retry_group=False
            for j in group:
                out=base/job_folder_name(j);rp=out/'result.json'
                if rp.exists() and read(rp).get('status')=='success':continue
                print(f"\n{j} | shared microbatch={micro}, accumulation={c['effective_batch']//micro}",flush=True)
                attempt=out/f'attempt_micro_{micro}'
                if (attempt/'training_history.jsonl').exists():(attempt/'training_history.jsonl').unlink()
                write(base/'progress.json',{'phase':'running','job':j,'micro_batch':micro})
                with (base/'orchestrator.log').open('a',encoding='utf-8') as log:log.write(json.dumps({'event':'start','job':j,'micro_batch':micro})+'\n')
                rc,result=launch(config,j,micro,attempt,'worker')
                with (base/'orchestrator.log').open('a',encoding='utf-8') as log:log.write(json.dumps({'event':'end','job':j,'status':result.get('status')})+'\n')
                result.update(j);result['attempt_path']=str(attempt.relative_to(ROOT));write(rp,result)
                if rc==42:
                    retry_group=True
                    # Invalidate every published result in this group immediately.
                    # Attempt folders remain as an audit trail, excluded from aggregates.
                    for member in group:
                        write(base/job_folder_name(member)/'result.json',{**member,'status':'invalidated_oom',
                              'error':'Group must restart at a smaller common batch'})
                    summarize(base)
                    print('OOM: restarting ALL methods and seeds for this model/dataset at a smaller shared batch.',flush=True)
                    break
                summarize(base)
                if rc or result.get('status')!='success':
                    raise RuntimeError(f"Run failed: {j} | {result.get('error')} | log: {result.get('worker_log')}")
            if not retry_group:break
    export_predictions(base)
    write(base/'progress.json',{'phase':'selected_models_complete','models':active_models})
    print('Results:',base,flush=True)


def run_model(model, datasets, seeds, methods):
    """Execute just this model; retain the common experiment identity and summaries."""
    import copy
    settings=copy.deepcopy(CONFIG)
    settings.update(datasets=list(datasets),seeds=list(seeds),methods=list(methods))
    settings=validate(settings)
    return run_all(settings,settings,models_to_run=[model])


def export_predictions(base):
    """Stream a labeled answer table without loading the entire benchmark into RAM."""
    columns=['model','dataset','method','seed','split_seed','checkpoint','checkpoint_epoch',
             'checkpoint_validation_loss','example_id','instruction','context','prompt',
             'expected_answer','generated_answer','prompt_truncated','generated_token_count',
             'normalized_exact','token_f1','rouge_l_f1','numeric_exact',
             'test_index','source_row_id','raw_gold_output','gold_answer','raw_output','prediction','correct','evaluation_status']
    count=0
    with (base/'test_predictions.jsonl').open('w',encoding='utf-8') as jf, \
         (base/'test_predictions.csv').open('w',encoding='utf-8-sig',newline='') as cf:
        writer=csv.DictWriter(cf,fieldnames=columns,extrasaction='ignore');writer.writeheader()
        for rp in sorted(base.glob('*/result.json')):
            result=read(rp)
            if result.get('status')!='success':continue
            attempt=local_path(result['attempt_path'])
            for checkpoint in result['evaluation_checkpoints']:
                with (attempt/'evaluation'/checkpoint/'predictions.jsonl').open(encoding='utf-8') as source:
                    for line in source:
                        record=json.loads(line);jf.write(json.dumps(record,ensure_ascii=False)+'\n')
                        writer.writerow(record);count+=1
    write(base/'prediction_export.json',{'rows':count,'format':'long; one row per example/model/method/seed/checkpoint'})
    export_comparison_tables(base)
    return count

def export_comparison_tables(base):
    """Disk-backed wide join by dataset/seed/example; no cross-seed alignment."""
    import sqlite3,random,shutil
    db_path=base/'prediction_comparison.sqlite'
    db=sqlite3.connect(db_path)
    db.execute('DROP TABLE IF EXISTS answers')
    db.execute('CREATE TABLE answers(dataset TEXT, seed INTEGER, example TEXT, variant TEXT, record TEXT, PRIMARY KEY(dataset,seed,example,variant))')
    variants=set()
    try:
        with (base/'test_predictions.jsonl').open(encoding='utf-8') as f:
            for line in f:
                row=json.loads(line);variant=row['model']+'__'+row['method']+'__'+row['checkpoint'];variants.add(variant)
                db.execute('INSERT INTO answers VALUES(?,?,?,?,?)',(row['dataset'],row['seed'],row['example_id'],variant,line))
        db.commit()
        db.execute('CREATE INDEX IF NOT EXISTS example_order ON answers(dataset,seed,example)')
        prefix=['dataset','seed','example_id','test_index','source_row_id','instruction','context','prompt','raw_gold_output','gold_answer']
        suffix=['raw_output','prediction','correct','evaluation_status']
        fields=prefix+[v+'__'+k for v in sorted(variants) for k in suffix]
        rng=random.Random(42);sample=[];seen=0
        with (base/'test_predictions_all_models.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            key=None;wide=None
            def emit(row):
                nonlocal seen
                writer.writerow(row);seen+=1
                if len(sample)<20:sample.append(dict(row))
                else:
                    i=rng.randrange(seen)
                    if i<20:sample[i]=dict(row)
            for dataset,seed,example,variant,line in db.execute('SELECT dataset,seed,example,variant,record FROM answers ORDER BY dataset,seed,example,variant'):
                r=json.loads(line);next_key=(dataset,seed,example)
                if key!=next_key:
                    if wide is not None:emit(wide)
                    wide={k:r.get(k,'') for k in prefix};key=next_key
                elif wide['raw_gold_output']!=r['raw_gold_output'] or wide['prompt']!=r['prompt']:
                    raise ValueError('Cannot align inconsistent references for '+str(next_key))
                for k in suffix:wide[variant+'__'+k]=r.get(k,'')
            if wide is not None:emit(wide)
        with (base/'random_test_examples.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(sample)
        shutil.copyfile(base/'test_predictions.csv',base/'test_predictions_long_format.csv')
    finally:db.close()


def write_reproducibility_bundle(base,c,selected,saved_nb):
    write(base/'experiment_config.json',c)
    (base/'source_notebook.ipynb').write_text(json.dumps(saved_nb,ensure_ascii=False,indent=1),encoding='utf-8')
    (base/'worker_source.py').write_text('\n\n'.join(''.join(cell['source']) for cell in saved_nb['cells'] if 'worker' in cell.get('metadata',{}).get('tags',[])),encoding='utf-8')
    (base/'constraints.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    write(base/'__huggingface_repos__.json',selected)
    write(base/'output_coverage.json',ZIP_OUTPUT_COVERAGE)

ZIP_OUTPUT_COVERAGE = {'README.md': 'Each run: best_checkpoint/ and last_checkpoint/ (model-specific tokenizer files supplied by save_pretrained)', '__huggingface_repos__.json': 'Experiment: __huggingface_repos__.json', 'adapter_config.json': 'Each run: best_checkpoint/ and last_checkpoint/ (model-specific tokenizer files supplied by save_pretrained)', 'adapter_model.safetensors': 'Each run: best_checkpoint/ and last_checkpoint/ (model-specific tokenizer files supplied by save_pretrained)', 'altlora_rank0_usage.json': 'Each run: <method>_rank0_usage.json', 'altlora_rank1_usage.json': 'Not applicable: single GPU; rank0 usage is saved, no invented second-GPU measurement', 'altlora_training.log': 'Each run: <method>_training.log and worker.log', 'altlora_training_usage.json': 'Each run: <method>_training_usage.json', 'benchmark_summary.csv': 'Experiment: benchmark_summary.csv', 'chat_template.jinja': 'Each run: best_checkpoint/ and last_checkpoint/ (model-specific tokenizer files supplied by save_pretrained)', 'constraints.txt': 'Experiment: constraints.txt', 'evaluation.log': 'Each run: evaluation/{best,last,base}/evaluation.log and full worker.log', 'evaluation_altlora.json': 'Each run: evaluation/{best,last,base}/evaluation_<method>.json', 'evaluation_split_altlora.json': 'Each run: evaluation/{best,last,base}/evaluation_<method>.json', 'experiment_config.json': 'Experiment: experiment_config.json', 'merges.txt': 'Each run: best_checkpoint/ and last_checkpoint/ (model-specific tokenizer files supplied by save_pretrained)', 'orchestrator.log': 'Experiment: orchestrator.log', 'progress.json': 'Each run: same basename; val_rows.json is additionally saved; experiment also has progress.json', 'random_test_examples.csv': 'Experiment: random_test_examples.csv', 'smollm2_full_lora_split_alt_worker.py': 'Experiment: worker_source.py and source_notebook.ipynb; archived for reproduction, not required to run notebook', 'special_tokens_map.json': 'Each run: best_checkpoint/ and last_checkpoint/ (model-specific tokenizer files supplied by save_pretrained)', 'split_altlora_rank0_usage.json': 'Each run: <method>_rank0_usage.json', 'split_altlora_rank1_usage.json': 'Not applicable: single GPU; rank0 usage is saved, no invented second-GPU measurement', 'split_altlora_training.log': 'Each run: <method>_training.log and worker.log', 'split_altlora_training_usage.json': 'Each run: <method>_training_usage.json', 'split_manifest.csv': 'Each run: same basename; val_rows.json is additionally saved; experiment also has progress.json', 'test_predictions_all_models.csv': 'Experiment: test_predictions_all_models.csv', 'test_predictions_long_format.csv': 'Experiment: test_predictions_long_format.csv', 'test_rows.json': 'Each run: same basename; val_rows.json is additionally saved; experiment also has progress.json', 'tokenizer.json': 'Each run: best_checkpoint/ and last_checkpoint/ (model-specific tokenizer files supplied by save_pretrained)', 'tokenizer_config.json': 'Each run: best_checkpoint/ and last_checkpoint/ (model-specific tokenizer files supplied by save_pretrained)', 'train_rows.json': 'Each run: same basename; val_rows.json is additionally saved; experiment also has progress.json', 'training_altlora.json': 'Each run: training_<method>.json', 'training_gpu_usage.csv': 'Experiment: training_gpu_usage.csv', 'training_split_altlora.json': 'Each run: training_<method>.json', 'vocab.json': 'Each run: best_checkpoint/ and last_checkpoint/ (model-specific tokenizer files supplied by save_pretrained)'}
