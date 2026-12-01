"""Incremental greedy decoding for the Bonsai hybrid text backbone."""
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from bonsai_trainer.graph import rms, rope


class Decoder:
    def __init__(self, model):
        self.model = model
        self.cache = {}
        self.mask = None
        self.positions = None

    def forward(self, sequences, keep=None):
        model = self.model
        device = model.final_norm.device
        x = pad_sequence([model.embed_tokens(ids.to(device)) for ids in sequences], batch_first=True)
        batch, length, _ = x.shape
        lengths = torch.tensor([len(ids) for ids in sequences], device=device)
        index = None if keep is None else torch.tensor(keep, device=device)
        if self.mask is None:
            positions = torch.arange(length, device=device).expand(batch, -1)
            self.mask = positions < lengths[:, None]
            self.positions = lengths
            prefill = True
        else:
            if index is not None:
                self.mask = self.mask.index_select(0, index)
                self.positions = self.positions.index_select(0, index)
            positions = self.positions[:, None]
            self.positions = self.positions + 1
            self.mask = F.pad(self.mask, (0, 1), value=True)
            prefill = False
        angles = positions[..., None] * model.rope_freq
        for i, block in enumerate(model.layers):
            state = self.cache.get(i)
            if state is not None and index is not None:
                state = tuple(value.index_select(0, index) for value in state)
            h = rms(x, block.attn_norm, model.spec.eps)
            if block.full:
                update, state = self.attention(block, h, angles, state)
            else:
                update, state = self.recurrent(block, h, lengths, state, prefill)
            self.cache[i] = state
            x = x + update
            rotated = block.ffn_up.rotate(rms(x, block.post_attention_norm, model.spec.eps))
            x = x + block.ffn_down(F.silu(block.ffn_gate(rotated, rotated=True)) *
                                   block.ffn_up(rotated, rotated=True))
        last = x[torch.arange(batch, device=device), lengths - 1]
        return model.lm_head(rms(last, model.final_norm, model.spec.eps))

    def attention(self, block, h, angles, state):
        s = block.spec
        b, t, _ = h.shape
        rotated = block.q.rotate(h)
        q, gate = block.q(rotated, rotated=True).reshape(b,t,s.heads,2*s.head_dim).chunk(2,-1)
        k = block.k(rotated, rotated=True).reshape(b,t,s.kv_heads,s.head_dim)
        v = block.v(rotated, rotated=True).reshape_as(k).transpose(1,2)
        q = torch.vmap(rope)(rms(q, block.q_norm, s.eps), angles).transpose(1,2)
        k = torch.vmap(rope)(rms(k, block.k_norm, s.eps), angles).transpose(1,2)
        if state is not None:
            k, v = torch.cat((state[0], k), 2), torch.cat((state[1], v), 2)
        # Right padding follows all real prefill queries. Mask gaps on later steps.
        mask = None if state is None else self.mask[:, None, None, :]
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=state is None,
                                                 enable_gqa=s.heads != s.kv_heads)
        return block.attn_output((result.transpose(1,2) * gate.sigmoid()).flatten(2)), (k,v)

    def recurrent(self, block, h, lengths, state, prefill):
        s = block.spec
        b,t,_ = h.shape
        rotated = block.qkv.rotate(h)
        raw = block.qkv(rotated, rotated=True)
        z = block.z(rotated, rotated=True).reshape(b,t,s.value_heads,-1)
        beta = F.linear(h, block.beta).sigmoid()
        decay = (F.softplus(F.linear(h, block.alpha) + block.dt) * block.decay).exp()
        n = s.conv - 1
        if state is None:
            history = raw.new_zeros((b, n, raw.shape[-1]))
            memory = h.new_zeros((b, s.value_heads, z.shape[-1], s.key_dim))
        else:
            history, memory = state
        window = torch.cat((history,raw),1)
        conv = F.silu((window.unfold(1,s.conv,1) * block.conv).sum(-1))
        history = window[torch.arange(b,device=h.device)[:,None],
                         lengths[:,None] + torch.arange(n,device=h.device)]
        q,k,v = conv.split((s.key_heads*s.key_dim,s.key_heads*s.key_dim,s.inner),-1)
        def normalize(x):
            return F.normalize(x.reshape(b,t,s.key_heads,s.key_dim),dim=-1,eps=s.eps).repeat(
                1,1,s.value_heads//s.key_heads,1)
        q,k = normalize(q),normalize(k)
        v = v.reshape_as(z)
        out = []
        for j in range(t):
            decayed = memory * decay[:,j,:,None,None]
            key = k[:,j].unsqueeze(-1)
            delta = (v[:,j] - (decayed @ key).squeeze(-1)) * beta[:,j,:,None]
            updated = decayed + delta.unsqueeze(-1) * key.transpose(-2,-1)
            memory = torch.where((lengths > j)[:,None,None,None],updated,memory) if prefill else updated
            out.append((memory @ q[:,j].unsqueeze(-1)).squeeze(-1))
        gated = rms(torch.stack(out,1) * s.key_dim**-0.5, block.ssm_norm,s.eps) * F.silu(z)
        if s.gdn_grouped:
            gated = gated.reshape(b,t,-1,s.key_heads,gated.shape[-1]).transpose(2,3)
        return block.ssm_out(gated.flatten(2)), (history,memory)
