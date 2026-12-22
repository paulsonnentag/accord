"""Decode presses with a pretrained small language model. No training.

The model writes the text token by token, but may only use tokens whose
letters fit the next presses. Each press sequence has exactly one probability
per possible text, so the best text is simply the one the language model
finds most likely among all texts with these presses.

Search: a beam that is synchronised at word ends. Within a word, a partial
spelling is dropped once enough finished words score better than it (adding
letters can only lower a score). All hypotheses of a sentence share one
key/value cache in which every token only sees its own ancestors.

Works with Llama-type models, e.g. HuggingFaceTB/SmolLM2-135M and -360M.
"""
import re

import numpy as np
import torch
import torch.nn.functional as F

from .model import DIGIT0, MARK_CHARS, MARKS, SPACE

_TOKEN = re.compile(r"^(?:[.!?]| ?[A-Za-z0-9]*(?:'[A-Za-z]*)?,?)\Z")
MODELS = {"135m": "HuggingFaceTB/SmolLM2-135M", "360m": "HuggingFaceTB/SmolLM2-360M"}


def _has_amx():
    try:
        return "amx_bf16" in open("/proc/cpuinfo").read()
    except OSError:
        return False


class TreeLlama:
    """Llama forward pass over a tree of tokens (one tree per sentence)."""

    def __init__(self, name, dtype=None):
        """dtype: weights of the matrix products; default bfloat16 where the CPU is fast at it."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name = MODELS.get(name.lower(), name)
        self.tok = AutoTokenizer.from_pretrained(name)
        m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
        assert m.config.model_type == "llama", "only Llama-type models are supported"
        c = self.cfg = m.config
        self.hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.nh, self.nkv, self.nl = c.num_attention_heads, c.num_key_value_heads, c.num_hidden_layers
        self.inv_freq = m.model.rotary_emb.inv_freq.float()
        self.eps = c.rms_norm_eps
        self.emb = m.model.embed_tokens.weight.data
        self.norm = m.model.norm.weight.data
        self.head = m.lm_head.weight.data
        self.layers = [dict(n1=l.input_layernorm.weight.data, n2=l.post_attention_layernorm.weight.data,
                            q=l.self_attn.q_proj.weight.data, k=l.self_attn.k_proj.weight.data,
                            v=l.self_attn.v_proj.weight.data, o=l.self_attn.o_proj.weight.data,
                            g=l.mlp.gate_proj.weight.data, u=l.mlp.up_proj.weight.data,
                            d=l.mlp.down_proj.weight.data) for l in m.model.layers]
        if dtype is None:
            dtype = torch.bfloat16 if _has_amx() else torch.float32
        self.dtype = dtype
        self.head = self.head.to(dtype)
        for l in self.layers:
            for k in "qkvogud":
                l[k] = l[k].to(dtype)
        self.n_params = sum(p.numel() for p in m.parameters())
        self.bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id

    def _rms(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def _lin(self, x, w):
        return F.linear(x.to(self.dtype), w).float()

    def _rope(self, x, cos, sin):
        a, b = x.chunk(2, -1)
        return x * cos + torch.cat((-b, a), -1) * sin

    @torch.no_grad()
    def forward(self, tree, tokens, parents):
        """Add tokens (children of existing nodes); returns (node ids, log-probs)."""
        n = len(tokens)
        ids, depth, mask = tree.add(parents)
        ang = depth[:, None].float() * self.inv_freq[None]
        ang = torch.cat((ang, ang), -1)
        cos, sin = ang.cos(), ang.sin()
        rep = self.nh // self.nkv
        x = self.emb[torch.tensor(tokens)]
        a, b = ids[0], ids[-1] + 1
        for li, L in enumerate(self.layers):
            h = self._rms(x, L["n1"])
            q = self._rope(self._lin(h, L["q"]).view(n, self.nh, self.hd).transpose(0, 1), cos, sin)
            k = self._rope(self._lin(h, L["k"]).view(n, self.nkv, self.hd).transpose(0, 1), cos, sin)
            v = self._lin(h, L["v"]).view(n, self.nkv, self.hd).transpose(0, 1)
            tree.K[li][:, a:b] = k
            tree.V[li][:, a:b] = v
            K = tree.K[li][:, :b].repeat_interleave(rep, 0)
            V = tree.V[li][:, :b].repeat_interleave(rep, 0)
            o = F.scaled_dot_product_attention(q[None], K[None], V[None], attn_mask=mask[None, None])[0]
            x = x + self._lin(o.transpose(0, 1).reshape(n, -1), L["o"])
            h = self._rms(x, L["n2"])
            x = x + self._lin(F.silu(self._lin(h, L["g"])) * self._lin(h, L["u"]), L["d"])
        logits = self._lin(self._rms(x, self.norm), self.head)
        return ids, logits.log_softmax(-1).numpy()


class Tree:
    def __init__(self, lm, cap=256):
        self.lm, self.cap, self.n = lm, cap, 0
        self.K = [torch.zeros(lm.nkv, cap, lm.hd) for _ in range(lm.nl)]
        self.V = [torch.zeros(lm.nkv, cap, lm.hd) for _ in range(lm.nl)]
        self.anc = torch.zeros(cap, cap, dtype=torch.bool)
        self.depth = torch.zeros(cap, dtype=torch.long)

    def _grow(self, need):
        cap = max(self.cap * 2, need)
        for S in (self.K, self.V):
            for i, t in enumerate(S):
                S[i] = torch.zeros(t.shape[0], cap, t.shape[2])
                S[i][:, :self.n] = t[:, :self.n]
        anc, dep = torch.zeros(cap, cap, dtype=torch.bool), torch.zeros(cap, dtype=torch.long)
        anc[:self.n, :self.n] = self.anc[:self.n, :self.n]
        dep[:self.n] = self.depth[:self.n]
        self.anc, self.depth, self.cap = anc, dep, cap

    def add(self, parents):
        n = len(parents)
        if self.n + n > self.cap:
            self._grow(self.n + n)
        ids = list(range(self.n, self.n + n))
        for i, p in zip(ids, parents):
            self.anc[i] = False
            if p is not None:
                self.anc[i] = self.anc[p]
                self.depth[i] = self.depth[p] + 1
            else:
                self.depth[i] = 0
            self.anc[i, i] = True
        self.n += n
        return ids, self.depth[ids], self.anc[ids, :self.n]

    def keep(self, nodes):
        """Drop everything that isn't an ancestor of nodes; returns old -> new ids."""
        alive = self.anc[nodes, :self.n].any(0).nonzero()[:, 0]
        m = len(alive)
        for S in (self.K, self.V):
            for t in S:
                t[:, :m] = t[:, alive]
        self.anc[:m, :m] = self.anc[alive][:, alive]
        self.anc[:m, m:] = False
        self.depth[:m] = self.depth[alive]
        self.n = m
        return {int(o): i for i, o in enumerate(alive)}


class Hyp:
    # node/logp describe the state *before* tok, or after it once tok is None
    __slots__ = ("score", "pos", "text", "node", "logp", "tok")

    def __init__(self, score, pos, text, node, logp, tok):
        self.score, self.pos, self.text = score, pos, text
        self.node, self.logp, self.tok = node, logp, tok


class LLMDecoder:
    def __init__(self, model, encoder, beam=8, margin=10.0, batch=16):
        self.lm = model if isinstance(model, TreeLlama) else TreeLlama(model)
        self.enc, self.beam, self.margin, self.batch = encoder, beam, margin, batch
        # tokens by press code; separate table for tokens that may start a sentence
        table, self.strs = {}, {}
        special = set(self.lm.tok.all_special_ids)
        for i in range(len(self.lm.tok)):
            s = self.lm.tok.decode([i])
            if i in special or not s or not _TOKEN.match(s):
                continue
            self.strs[i] = s
            table.setdefault(self.code(s), []).append(i)
        self.table = {k: np.array(v) for k, v in table.items()}
        self.cap_table = {}
        for k, v in self.table.items():
            letters = [i for i in v if any(c.isalpha() for c in self.strs[i])]
            ok = [i for i in v if i not in set(letters)
                  or next(c for c in self.strs[i] if c.isalnum()).isupper()
                  or next(c for c in self.strs[i] if c.isalnum()).isdigit()]
            if ok:
                self.cap_table[k] = np.array(ok)
        self.max_code = max(map(len, self.table))
        self.forwards = 0

    def code(self, s):
        out = []
        for c in s:
            if c.isalpha():
                out.append(self.enc.press_of[c.lower()])
            elif c.isdigit():
                out.append(DIGIT0 + int(c))
            elif c == " ":
                out.append(SPACE)
            elif c in MARKS:
                out.append(MARKS[c])
        return tuple(out)

    def _expand(self, h, seq, end, floor):
        """Children of h within the current word whose score is above floor."""
        last = h.text[-1:]
        at_word = h.pos == 0 or seq[h.pos - 1] == SPACE
        starts = (not h.text) or (last in MARK_CHARS.values()) or \
                 (last == " " and h.text[-2:-1] in MARK_CHARS.values())
        table = self.cap_table if starts else self.table
        out = []
        for L in range(0, min(self.max_code, end - h.pos) + 1):
            ids = table.get(tuple(seq[h.pos:h.pos + L]))
            if ids is None:
                continue
            sc = h.score + h.logp[ids]
            good = np.nonzero(sc > floor)[0]
            if len(good) > 4 * self.beam:
                good = good[np.argpartition(-sc[good], 4 * self.beam)[:4 * self.beam]]
            for g in good:
                i = int(ids[g])
                s, p = self.strs[i], h.pos + L
                if s[0] in "'," and (at_word or not last.isalnum() and not (s == "," and last == "'")):
                    continue
                if s.endswith(",") and not (p < len(seq) and seq[p] == SPACE):
                    continue  # commas only at a word end
                if last == "," and s[0] != " ":
                    continue
                out.append(Hyp(float(sc[g]), p, h.text + s, h.node, None, i))
        return out

    def _run(self, tree, hyps):
        """Feed the last token of each hypothesis to the model."""
        ids, lp = self.lm.forward(tree, [h.tok for h in hyps], [h.node for h in hyps])
        self.forwards += 1
        for h, i, l in zip(hyps, ids, lp):
            h.node, h.logp, h.tok = i, l, None

    def decode(self, ids, trace=None):
        """Best text for a press sequence. trace (a list) receives the best
        text after every word, i.e. what is on screen while typing."""
        seq = []
        for i, t in enumerate(ids):  # the thumb marks include the space
            seq.append(t)
            if t in MARK_CHARS and i + 1 < len(ids):
                seq.append(SPACE)
        trailing = 0
        while seq and seq[-1] == SPACE:
            seq.pop()
            trailing += 1
        if not seq:
            return ""
        ends = [i for i, t in enumerate(seq) if t == SPACE and i > 0] + [len(seq)]
        tree = Tree(self.lm)
        root = Hyp(0.0, 0, "", None, None, self.lm.bos)
        self._run(tree, [root])
        beam = [root]
        for end in ends:
            done, part, used = {}, beam, {}
            floor = -1e30
            while part:
                part = [h for h in part if h.score > floor and used.get(h.pos, 0) < 2 * self.beam]
                part.sort(key=lambda h: -(h.score + 2.0 * h.pos))
                now, part = part[:self.batch], part[self.batch:]
                if not now:
                    break
                for h in now:
                    used[h.pos] = used.get(h.pos, 0) + 1
                need = [h for h in now if h.tok is not None]
                if need:
                    self._run(tree, need)
                fresh = {}
                for h in now:
                    for c in self._expand(h, seq, end, floor):
                        d = done if c.pos == end else fresh
                        key = c.text if c.pos == end else (c.text, c.pos)
                        if key not in d or d[key].score < c.score:
                            d[key] = c
                part += fresh.values()
                if done:
                    top = sorted((h.score for h in done.values()), reverse=True)
                    floor = top[0] - self.margin
                    if len(top) >= self.beam:
                        floor = max(floor, top[self.beam - 1])
            beam = sorted(done.values(), key=lambda h: -h.score)[:self.beam]
            beam = [h for h in beam if h.score > beam[0].score - self.margin]
            if trace is not None:
                trace.append(beam[0].text)
            if end != len(seq):
                remap = tree.keep([h.node for h in beam])
                for h in beam:
                    h.node = remap[h.node]
        self.last_beam = [(h.score, h.text) for h in beam]
        return beam[0].text
