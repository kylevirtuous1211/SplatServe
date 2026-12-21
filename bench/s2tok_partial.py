"""Partial update for S2Tok (G55-G57, LOG.md): each step only k of the M scene tokens go through the backbone and the
decoder; the others keep their tokens and their last decoded Gaussians.

S2Tok's own step (third_party/S2Tok/s2tok/model.py) runs every scene token through 27 blocks and re-decodes every
token's 32 Gaussians on every frame. PartialStep calls the model's own pieces (_encode, _admit, _decode,
_color_features, gaussian_head, _next_positions) on a memory cut to the active rows and puts the results back in the
original order. The admission head always sees all M rows (the active ones updated this step, the frozen ones as
stored), so a frozen token can still be attended to, chosen next step, and keep duplicates out of the memory.

Selectors pick the next step's active set from the M + K tokens after a step; the K just admitted are always in it:
  attn    the admission head's cross-attention weights of this frame's patches over the M scene tokens, summed over
          the patches (the frames are adjacent, so this frame's attention stands for the next one's);
  recent  the k most recently admitted tokens (the memory is append-only, so the last k rows);
  random  k uniformly at random, from a seeded generator;
  rr      round robin (G60): a cursor walks the memory in order, so at a full memory every token is refreshed every
          M / k steps, and the active set is one contiguous run of tokens.
  stride  (G66) every (n // r)-th of the n choosable tokens, r the slots left beside the just-admitted ones, from a
          phase that advances one token a step, wrapping: rr's refresh period, with the active set spread over the
          whole memory.
With k >= M every row is active and the same gather path runs, so the result equals model.step bit for bit
(check-partial in bench/wholescene_step0.py tests this).
"""
import contextlib

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

FIELDS = ("means", "scales", "quats", "opacities", "sh")


def stride_pick(rest, room, phase):
    """`room` of the sorted indices `rest`, every (n // room)-th from position `phase` on, wrapping around the end."""
    n = rest.numel()
    if room <= 0 or n == 0:
        return rest[:0]
    s = max(1, n // room)
    return rest[(phase % n + s * torch.arange(min(room, n), device=rest.device)) % n]


class PartialStep:
    def __init__(self, model, k, select, precision="bf16", seed=0):
        assert select in ("attn", "recent", "random", "rr", "stride"), select
        self.model, self.k, self.select, self.precision, self.seed = model, k, select, precision, seed
        self.generator = torch.Generator(device="cuda").manual_seed(seed)
        self.cursor = 0  # rr: the first token index the next step's window may start at; stride: the phase
        self.gaussians = None  # {field: [M * 32, ...]} of every token, in token order
        self.score = None  # [M] attention of the last frame over the tokens, +inf for the tokens it admitted
        self.active = None  # [k'] sorted indices of the next step's active tokens
        self.ever_active = None  # [M] bool
        self.last_active = 0

    def __call__(self, image, memory):
        model = self.model
        if memory.num_frames == 0:
            out, memory = model.step(image, memory, precision=self.precision)
            self._after(out, memory, torch.full((memory.num_tokens,), float("inf"), device=image.device))
            self.last_active = 0
            return out, memory
        return self._partial(image, memory)

    def dump(self):
        """The cache as tensors under "_" keys, so the live server keeps it in the user's state beside the memory; the
        generator's state and the cursor travel too, so a PartialStep rebuilt each update draws what one kept would."""
        out = {f"_g_{name}": value for name, value in self.gaussians.items()}
        out.update(_score=self.score, _ever=self.ever_active, _rng=self.generator.get_state(),
                   _cursor=torch.tensor(self.cursor))
        return out

    def load(self, cache):
        if cache:
            self.gaussians = {name: cache[f"_g_{name}"] for name in FIELDS}
            self.score, self.ever_active = cache["_score"], cache["_ever"]
            self.generator.set_state(cache["_rng"])
            self.cursor = int(cache["_cursor"])

    def _choose(self, M):
        if self.k >= M:
            return torch.arange(M, device=self.score.device)
        if self.select == "recent":
            return torch.arange(M - self.k, M, device=self.score.device)
        forced = torch.isinf(self.score).nonzero(as_tuple=True)[0]
        rest = (~torch.isinf(self.score)).nonzero(as_tuple=True)[0]
        room = max(self.k - forced.numel(), 0)
        if self.select == "attn":
            pick = rest[self.score[rest].topk(min(room, rest.numel())).indices]
        elif self.select == "rr":
            start = int(torch.searchsorted(rest, self.cursor))
            pick = torch.cat([rest[start:], rest[:start]])[:room]
            if pick.numel():
                self.cursor = int(pick[-1]) + 1
        elif self.select == "stride":
            pick = stride_pick(rest, room, self.cursor)
            self.cursor += 1
        else:
            pick = rest[torch.randperm(rest.numel(), generator=self.generator, device=rest.device)[:room]]
        return torch.cat([forced, pick]).sort().values

    def _after(self, out, memory, score):
        self.gaussians = {name: getattr(out.gaussians, name) for name in FIELDS}
        self.score = score
        ever = torch.zeros(memory.num_tokens, dtype=torch.bool, device=score.device)
        if self.ever_active is not None:
            ever[: self.ever_active.numel()] = self.ever_active
        if self.active is not None:
            ever[self.active] = True
        ever[torch.isinf(score)] = True
        self.ever_active = ever

    @torch.no_grad()
    def _partial(self, image, memory):
        from s2tok.gaussians import Gaussians
        from s2tok.model import SceneMemory, StepOutput
        model, bf16 = self.model, self.precision == "bf16"
        if image.dim() == 3:
            image = image[None]
        M, G = memory.num_tokens, model.config.gaussians_per_token
        active = self.active = self._choose(M)
        self.last_active = int(active.numel())
        sub = SceneMemory(tokens=memory.tokens[active], colors=memory.colors[active],
                          positions=memory.positions[active], lam_top=memory.lam_top, lam_bot=memory.lam_bot,
                          num_frames=memory.num_frames)
        weights = []
        hook = model.admission_head.cross.register_forward_hook(lambda module, inputs, output: weights.append(output[1]))
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()
        try:
            with autocast:
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION) if bf16 else contextlib.nullcontext():
                    enc = model._encode(image, sub)
                tokens = memory.tokens.clone()
                tokens[active] = enc["scene_tokens"].to(tokens.dtype)
                admitted, prob = model._admit(enc["frame_tokens"], tokens, M)
                scene_dec, patch_dec = model._decode(enc["scene_feats"], enc["frame_feats"], admitted)
                patch_colors = model._color_features(image, admitted)
                head_in = torch.cat([torch.cat([scene_dec, memory.colors[active].unsqueeze(0)], dim=-1),
                                     torch.cat([patch_dec, patch_colors], dim=-1)], dim=1)
                with torch.autocast("cuda", enabled=False):
                    fresh = model.gaussian_head(head_in[0].float())
                k_active = active.numel()
                merged = {}
                for name in FIELDS:
                    old = self.gaussians[name].reshape(M, G, *self.gaussians[name].shape[1:]).clone()
                    new = getattr(fresh, name).reshape(k_active + admitted.numel(), G, *old.shape[2:])
                    old[active] = new[:k_active]
                    merged[name] = torch.cat([old, new[k_active:]], dim=0).reshape(-1, *old.shape[2:])
                gaussians = Gaussians(**merged)
                positions, lam_top, lam_bot = model._next_positions(gaussians)
                new_patches = torch.gather(enc["frame_tokens"], 0, admitted.view(-1, 1).expand(-1, model.embed_dim))
                next_memory = SceneMemory(tokens=torch.cat([tokens, new_patches], dim=0),
                                          colors=torch.cat([memory.colors, patch_colors[0]], dim=0),
                                          positions=positions, lam_top=lam_top, lam_bot=lam_bot,
                                          num_frames=memory.num_frames + 1)
                log_scale = model.scale_head(enc["scale_token"])[0, 0]
        finally:
            hook.remove()
        attention = weights[0][0].float().sum(dim=0)  # [M]: this frame's T patches over the M scene tokens
        score = torch.cat([attention, torch.full((admitted.numel(),), float("inf"), device=attention.device)])
        out = StepOutput(gaussians=gaussians, admitted=admitted, admission_prob=prob, log_scale=log_scale.float())
        self._after(out, next_memory, score)
        return out, next_memory
