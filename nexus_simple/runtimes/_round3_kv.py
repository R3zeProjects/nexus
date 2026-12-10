"""Opt-in speculative inference for unpadded, batch-one causal LM sessions."""
import torch


class HFCausalKV:
    """Adapter for eval-mode, full-context decoder-only models with crop-able KV.

    No sliding-window, encoder-decoder, quantized/static cache or padding support.
    A model-specific adapter may implement advance(ids,cache) and crop(cache,n).
    """
    def __init__(self, model):
        if model.training:
            raise ValueError('use model.eval() for generation')
        cfg = model.config
        if getattr(cfg,'is_encoder_decoder',False) or getattr(cfg,'sliding_window',None):
            raise ValueError('requires a full-context decoder-only model')
        self.model = model

    def advance(self, ids, cache):
        out = self.model(input_ids=ids,past_key_values=cache,use_cache=True,return_dict=True)
        if out.past_key_values is None:
            raise ValueError('model did not return a KV cache')
        return out.logits,out.past_key_values

    def crop(self, cache, n):
        if isinstance(cache,tuple):
            if any(len(layer)!=2 or any(t.ndim != 4 for t in layer) for layer in cache):
                raise ValueError('unsupported legacy KV layout; supply a model-specific adapter')
            return tuple(tuple(t[:,:,:n,:] for t in layer) for layer in cache)
        if callable(getattr(cache,'crop',None)):
            get_len = getattr(cache,'get_seq_length',None)
            if callable(get_len):
                drop = int(get_len()) - int(n)
                if drop > 0:
                    cache.crop(-drop)
                return cache
            cache.crop(n)
            return cache
        raise ValueError('unsupported KV cache; provide an adapter with exact crop semantics')


@torch.inference_mode()
def generate_cached(decoder, ids, limit, target, draft):
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0 or limit < 0:
        raise ValueError('expected nonempty unpadded [1,T] IDs and nonnegative limit')
    if limit == 0:
        return ids
    pos = ids.shape[1]
    end = pos + limit
    out = ids.new_empty(1,end)
    out[:,:pos] = ids
    tc = dc = None
    greedy = decoder.temperature <= 1e-5

    def advance(model, tokens, cache, counter):
        logits,cache = model.advance(tokens,cache)
        if logits.ndim!=3 or logits.shape[:2] != tokens.shape:
            raise ValueError('adapter must return [1,new_tokens,vocab] logits')
        decoder.stats[counter] += 1
        return logits,cache

    if pos>1:
        _,tc = advance(target,ids[:,:-1],None,'target_calls'); del _
        if limit>1:
            _,dc = advance(draft,ids[:,:-1],None,'draft_calls'); del _
    while pos < end:
        k = min(decoder.gamma,end-pos-1)
        proposed = []
        qs = []
        token = out[:,pos-1:pos]
        for _ in range(k):
            logits,dc = advance(draft,token,dc,'draft_calls')
            last = logits[:,-1,:]
            if greedy:
                token = last.argmax(-1,keepdim=True)
            else:
                q = (last.float()/decoder.temperature).softmax(-1)
                qs.append(q)
                token = torch.multinomial(q,1)
            proposed.append(token)
        window = torch.cat([out[:,pos-1:pos],*proposed],dim=1) if k else out[:,pos-1:pos]
        logits,tc = advance(target,window,tc,'target_calls')
        accepted = k
        if greedy:
            picks = logits.argmax(-1)
            if k:
                diff = (picks[:,:k] != window[:,1:]).nonzero()
                if diff.numel():
                    accepted = int(diff[0,1])
            correction = picks[:,accepted:accepted+1]
        else:
            ps = (logits.float()/decoder.temperature).softmax(-1)
            for j,(q,tok) in enumerate(zip(qs,proposed)):
                p = ps[:,j,:]
                if bool(torch.rand((1,1),device=p.device)*q.gather(1,tok) >= p.gather(1,tok)):
                    accepted = j
                    res = (p-q).clamp_min(0)
                    res = res if float(res.sum()) > 1e-12 else p
                    correction = torch.multinomial(res,1)
                    break
            else:
                correction = torch.multinomial(ps[:,k,:],1)
        if accepted:
            out[:,pos:pos+accepted] = window[:,1:1+accepted]
        out[:,pos+accepted:pos+accepted+1] = correction
        decoder.stats['accepted_tokens'] += accepted
        decoder.stats['total_tokens'] += accepted+1
        if pos+accepted+1 < end:
            if accepted < k:
                tc = target.crop(tc,pos+accepted)
                dc = draft.crop(dc,pos+accepted)
            elif k:
                _,dc = advance(draft,proposed[-1],dc,'draft_calls'); del _
        pos += accepted+1
    return out
