"""Language-model evidence across a cut.

For a candidate join, the last complete line above the cut and the first
complete line below it are scored by pointwise mutual information:

    pmi = log P(lower | upper) - log P(lower)

Plain log P(lower | upper) mostly measures how common the lower line is; PMI
measures how much the upper line *predicts* it, which is the question.
Lines are joined with a space: a wrapped line inside a paragraph continues the
sentence, and the newline is only layout.
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .serbian import to_latin

# Chosen by model1_reassembly/single_page/lm_bakeoff.py on held-out Serbian government text (28 Oct 2026):
# with Latin transliteration it scored 100% on the swap and foreign-chunk tests and
# 72% next-line top-1, against 34% for Qwen3-0.6B. JeRTeh, CC BY-SA 4.0.
DEFAULT_MODEL = "jerteh/gpt2-vrabac"


class LineScorer:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None, batch: int = 64,
                 latin: bool = True):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        # fp16 on the GPU: ~2.4x faster, PMI within ~3% of fp32 in our checks
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        self.model.to(self.device).eval()
        self.batch = batch
        self.latin = latin   # transliterate Cyrillic before scoring (see serbian.py)
        self.bos = self.tok.bos_token or self.tok.eos_token or "\n"
        vocab = self.model.get_input_embeddings().num_embeddings
        if any(i >= vocab for i in self.tok(self.bos, add_special_tokens=False).input_ids):
            self.bos = "\n"   # some tokenizers declare a special token the model has no row for
        self._uncond: dict[str, float] = {}

    @torch.no_grad()
    def _logprob(self, contexts: list[str], targets: list[str]) -> list[tuple[float, int]]:
        """Sum of log-probs of each target given its context, and target token count."""
        if self.latin:
            contexts, targets = [to_latin(c) for c in contexts], [to_latin(t) for t in targets]
        out = []
        for s in range(0, len(contexts), self.batch):
            ctx_ids = [self.tok(c, add_special_tokens=False).input_ids for c in contexts[s:s + self.batch]]
            tgt_ids = [self.tok(t, add_special_tokens=False).input_ids[:48] for t in targets[s:s + self.batch]]
            seqs = [c[-64:] + t for c, t in zip(ctx_ids, tgt_ids)]
            width = max(len(x) for x in seqs)
            # Padding is masked out; id 0 is always inside the embedding table (some
            # tokenizers declare a pad id one past the end of it)
            ids = torch.full((len(seqs), width), 0, dtype=torch.long)
            att = torch.zeros_like(ids)
            for k, x in enumerate(seqs):
                ids[k, :len(x)] = torch.tensor(x)
                att[k, :len(x)] = 1
            ids, att = ids.to(self.device), att.to(self.device)
            logits = self.model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            # log p(token t | prefix) gathered on the device: only [batch, len] comes back
            tok_lp = logits.gather(-1, ids[:, 1:, None])[..., 0] - torch.logsumexp(logits, dim=-1)
            mask = torch.zeros_like(tok_lp)
            for k, (c, t) in enumerate(zip(ctx_ids, tgt_ids)):
                start = len(c[-64:])
                mask[k, start - 1:start - 1 + len(t)] = 1
            totals = (tok_lp * mask).sum(dim=1).cpu().tolist()
            out += [(tot, len(t)) for tot, t in zip(totals, tgt_ids)]
        return out

    def unconditional(self, lines: list[str]) -> None:
        todo = sorted({l for l in lines if l not in self._uncond})
        for line, (lp, _) in zip(todo, self._logprob([self.bos] * len(todo), [" " + l for l in todo])):
            self._uncond[line] = lp

    def pmi(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """[n, 2]: PMI in nats, and PMI per target token."""
        if not pairs:
            return np.zeros((0, 2), np.float32)
        self.unconditional([b for _, b in pairs])
        cond = self._logprob([self.bos + a for a, _ in pairs], [" " + b for _, b in pairs])
        out = np.empty((len(pairs), 2), np.float32)
        for k, ((a, b), (lp, n)) in enumerate(zip(pairs, cond)):
            gain = lp - self._uncond[b]
            out[k] = gain, gain / max(n, 1)
        return out


    def fluency(self, texts: list[str], max_chars: int = 300) -> np.ndarray:
        """Mean log-prob per character of each text (nan if too short to judge).

        Text OCR'd from an upside-down strip is gibberish whatever the script,
        so comparing a piece's two orientations by fluency tells which way up
        it is, in any language the model knows.
        """
        out = np.full(len(texts), np.nan, np.float32)
        keep = [k for k, t in enumerate(texts) if sum(c.isalpha() for c in t) >= 12]
        if keep:
            clipped = [" " + " ".join(texts[k].split())[:max_chars] for k in keep]
            for k, t, (lp, _) in zip(keep, clipped, self._logprob([self.bos] * len(keep), clipped)):
                out[k] = lp / len(t)
        return out


class DiscriminatorScorer:
    """Fluency from an ELECTRA discriminator such as BERTić (classla/bcms-bertic).

    The discriminator was trained to flag tokens that were swapped in by a
    generator, which is close to what scrambled strip chunks look like. Fluency
    is the mean log-probability that each token is original. It cannot score
    one line given another, so it serves the shredder case (whole lines), not PMI.
    """

    def __init__(self, model_name: str = "classla/bcms-bertic", device: str | None = None, batch: int = 64):
        from transformers import AutoModelForPreTraining
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForPreTraining.from_pretrained(model_name).to(self.device).eval()
        self.batch = batch

    @torch.no_grad()
    def fluency(self, texts: list[str], max_chars: int = 300) -> np.ndarray:
        out = np.full(len(texts), np.nan, np.float32)
        keep = [k for k, t in enumerate(texts) if sum(c.isalpha() for c in t) >= 12]
        for s in range(0, len(keep), self.batch):
            ks = keep[s:s + self.batch]
            enc = self.tok([" ".join(texts[k].split())[:max_chars] for k in ks], padding=True,
                           truncation=True, max_length=128, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.float()                  # >0 means "replaced"
            real = torch.nn.functional.logsigmoid(-logits) * enc["attention_mask"]
            scores = (real.sum(1) / enc["attention_mask"].sum(1)).cpu().numpy()
            out[ks] = scores
        return out


def usable(line: str) -> bool:
    """Skip OCR debris: very short or mostly non-letters."""
    letters = sum(c.isalpha() for c in line)
    return letters >= 6 and letters >= 0.5 * len(line)
