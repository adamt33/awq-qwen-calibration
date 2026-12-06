"""Unchanged data capture and sliding-window scoring functions from the earlier Qwen studies."""
import hashlib
import math
import torch
from tqdm.auto import tqdm


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


@torch.inference_mode()
def evaluate(model, tokens, context_length, stride):
    require(0 < stride < context_length, 'Invalid evaluation stride.')
    model.eval()
    n = tokens.shape[1]
    require(n > 1 and tokens.shape[0] == 1, 'Expected one test token stream.')
    device = next(model.parameters()).device
    total_nll, scored, previous_end = 0.0, 0, 0
    windows = 1 + max(0, math.ceil((n - context_length) / stride))
    with tqdm(total=windows, desc='Biomedical AWQ evaluation') as progress:
        for begin in range(0, n, stride):
            end = min(begin + context_length, n)
            new_tokens = end - previous_end
            inputs = tokens[:, begin:end].to(device)
            labels = inputs.clone()
            labels[:, :-new_tokens] = -100
            outputs = model(input_ids=inputs, labels=labels, use_cache=False)
            count = (labels[:, 1:] != -100).sum().item()
            loss = outputs.loss.item()
            require(math.isfinite(loss), 'Non-finite evaluation loss.')
            total_nll += loss * count
            scored += count
            previous_end = end
            del outputs, inputs, labels
            progress.update(1)
            if end == n:
                break
    require(scored == n - 1, 'Evaluation token count differs.')
    return {'perplexity': math.exp(total_nll / scored), 'scored_tokens': scored,
            'representation': 'simulated_4bit_weights_stored_as_fp16'}


def token_hash(tokens):
    return hashlib.sha256(tokens.detach().cpu().contiguous().numpy().astype('<i8', copy=False).tobytes()).hexdigest()


def capture_inputs(model, token_ids):
    import torch
    from tqdm.auto import tqdm
    class Captured(Exception):
        pass
    def cpu_tree(value):
        if isinstance(value,torch.Tensor): return value.detach().cpu()
        if isinstance(value,dict): return {k:cpu_tree(v) for k,v in value.items()}
        if isinstance(value,(tuple,list)): return type(value)(cpu_tree(v) for v in value)
        if value is None or isinstance(value,(bool,int,float,str)): return value
        raise TypeError(f'Unexpected captured argument: {type(value)}')
    def same(a,b):
        if type(a) is not type(b): return False
        if isinstance(a,torch.Tensor): return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
        if isinstance(a,dict): return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
        if isinstance(a,(tuple,list)): return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
        return a==b
    captured, shared = [], None
    device = next(model.parameters()).device
    def hook(module,args,kwargs):
        nonlocal shared
        kwargs = dict(kwargs)
        if len(args)==1: hidden=args[0]
        elif not args and 'hidden_states' in kwargs: hidden=kwargs.pop('hidden_states')
        else: raise RuntimeError('Unexpected decoder call layout.')
        cpu_kwargs = cpu_tree(kwargs)
        if shared is None: shared=cpu_kwargs
        else: require(same(shared,cpu_kwargs), 'Calibration masks/positions differ between blocks.')
        captured.append(hidden.detach().cpu())
        raise Captured()
    handle=model.model.layers[0].register_forward_pre_hook(hook,with_kwargs=True)
    try:
        with torch.no_grad():
            for row in tqdm(token_ids.split(1),desc='Collecting calibration inputs'):
                before=len(captured)
                try: model(input_ids=row.to(device),use_cache=False)
                except Captured: pass
                require(len(captured)==before+1, 'Capture failed.')
    finally:
        handle.remove()
    inputs=torch.cat(captured,dim=0)
    require(torch.isfinite(inputs).all().item(), 'Non-finite calibration inputs.')
    return inputs, shared
