import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import warnings
import math


def build_bin_features(bin_df, total_bins=24):
    """Build per-bin feature vectors, including a normalized relative-position feature."""
    feats = []
    for i, r in enumerate(bin_df.itertuples()):
        rel_pos = float(i) / max(1, total_bins)
        feats.append([r.mean, r.std, r.min, r.max, r.slope, float(r.n), rel_pos])

    x = np.asarray(feats, dtype=np.float32)  # [K, 7]
    mu = x.mean(0, keepdims=True)
    sigma = x.std(0, keepdims=True) + 1e-6
    x = (x - mu) / sigma
    return torch.from_numpy(x), {"mu": mu, "sigma": sigma}


class TextEmbedder(nn.Module):
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", max_sentences=16):
        super().__init__()
        self.model = None
        self.dim = 384
        self.max_sentences = max_sentences

        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.dim = self.model.get_sentence_embedding_dimension()
        except Exception as e:
            warnings.warn(f"TextEmbedder fallback (No SentenceTransformer): {e}")
            self.dim = 128

    def _split_and_pad(self, texts: list[str]):
        """Split each text into sentences and pad to a common length within the batch.

        Returns:
            flat_sentences: sentences from every item in the batch, flattened
            mask: [B, Max_S] marking which positions are real (non-padding) sentences
        """
        batch_sentences = []
        for t in texts:
            sents = t.replace("||", ".").split(".")
            sents = [s.strip() for s in sents if len(s.strip()) > 5][:self.max_sentences]
            if len(sents) == 0:
                sents = ["empty"]
            batch_sentences.append(sents)

        max_len = max([len(s) for s in batch_sentences])
        max_len = min(max_len, self.max_sentences)

        flat_sents = []
        mask = torch.zeros((len(texts), max_len), dtype=torch.bool)

        for i, sents in enumerate(batch_sentences):
            curr_len = min(len(sents), max_len)
            flat_sents.extend(sents[:curr_len])
            flat_sents.extend([""] * (max_len - curr_len))
            mask[i, :curr_len] = True

        return flat_sents, mask, max_len

    @torch.no_grad()
    def forward(self, texts: list[str]):
        """Returns: [B, S, D], mask [B, S]"""
        device = next(self.parameters()).device if self.model else torch.device("cpu")

        if self.model is not None:
            flat_sents, mask, seq_len = self._split_and_pad(texts)
            embeddings = self.model.encode(flat_sents, convert_to_tensor=True, show_progress_bar=False)
            embeddings = embeddings.to(device)
            embeddings = embeddings.view(len(texts), seq_len, self.dim)
            return embeddings.clone(), mask.to(device)

        B = len(texts)
        S = 5
        return torch.zeros((B, S, self.dim), device=device), torch.ones((B, S), dtype=torch.bool, device=device)


class ImageEmbedder(nn.Module):
    def __init__(self, model_name="openai/clip-vit-base-patch16"):
        super().__init__()
        self.dim = 512
        try:
            from transformers import CLIPModel, CLIPProcessor
            self.processor = CLIPProcessor.from_pretrained(model_name)
            self.model = CLIPModel.from_pretrained(model_name)
            for p in self.model.parameters():
                p.requires_grad = False
            self.dim = self.model.config.projection_dim
        except Exception:
            self.model = None

    @torch.no_grad()
    def forward(self, pil_images: list):
        if self.model is None or not pil_images:
            return torch.zeros((len(pil_images) if pil_images else 1, 1, self.dim))  # [B, 1, D]

        inputs = self.processor(images=pil_images, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        feats = self.model.get_image_features(**inputs)
        feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
        return feats.unsqueeze(1).clone()  # [B, 1, D]


class TimeEncoder(nn.Module):
    def __init__(self, in_dim=7, d_model=128, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        enc = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 2, dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)

        self.pos_emb = nn.Parameter(torch.zeros(1, 512, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

    def forward(self, x):  # x: [B, K, F]
        B, K, _ = x.shape
        h = self.proj(x) + self.pos_emb[:, :K, :]
        return self.encoder(h)  # [B, K, D]


class TriModalGateTime(nn.Module):
    def __init__(self, in_dim=7, d_model=128, n_heads=4, n_layers=2,
                 txt_model="sentence-transformers/all-MiniLM-L6-v2",
                 ablation_mode: str = "full"):
        """Trimodal Budgeted Network (the gate).

        ablation_mode:
            - "full"        : time series + text + visual, via cross-attention
            - "time_only"   : time series only, no context
            - "text_only"   : time series + text guidance only
            - "visual_only" : time series + visual guidance only
        """
        super().__init__()

        assert ablation_mode in ["full", "time_only", "visual_only", "text_only"], \
            f"Unknown ablation_mode: {ablation_mode}"
        self.ablation_mode = ablation_mode

        self.time_enc = TimeEncoder(in_dim, d_model, n_heads, n_layers)
        self.txt_enc = TextEmbedder(txt_model)
        self.img_enc = ImageEmbedder()

        self.txt_proj = nn.Linear(self.txt_enc.dim, d_model)
        self.img_proj = nn.Linear(self.img_enc.dim, d_model)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=4, batch_first=True, dropout=0.1
        )
        self.norm = nn.LayerNorm(d_model)

        self.scorer = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, bin_feats, raw_texts, raw_images=None):
        """
        bin_feats: [B, K, F]
        raw_texts: List[str] (length B)
        raw_images: List[PIL.Image] or None
        """
        h_time = self.time_enc(bin_feats)  # [B, K, D]

        if self.ablation_mode == "time_only":
            h_fused = h_time
            logits = self.scorer(h_fused).squeeze(-1)  # [B, K]
            scores = torch.sigmoid(logits)
            return scores, None

        B = bin_feats.size(0)
        device = bin_feats.device

        h_text, t_mask = None, None
        if self.ablation_mode in ["full", "text_only"]:
            t_emb, t_mask = self.txt_enc(raw_texts)          # [B, S, D_txt], [B, S]
            t_emb = t_emb.detach().clone()
            h_text = self.txt_proj(t_emb)                    # [B, S, D]

        h_img, i_mask = None, None
        if self.ablation_mode in ["full", "visual_only"]:
            if raw_images:
                i_emb = self.img_enc(raw_images)              # [B, 1, D_img]
                h_img = self.img_proj(i_emb)                  # [B, 1, D]
            else:
                h_img = torch.zeros(B, 1, self.img_proj.out_features, device=device)
            i_mask = torch.ones((B, 1), dtype=torch.bool, device=device)

        if self.ablation_mode == "full":
            key_val = torch.cat([h_text, h_img], dim=1)          # [B, S+1, D]
            key_mask = torch.cat([t_mask, i_mask], dim=1)
        elif self.ablation_mode == "text_only":
            key_val = h_text
            key_mask = t_mask
        elif self.ablation_mode == "visual_only":
            key_val = h_img
            key_mask = i_mask
        else:
            raise RuntimeError(f"Unexpected ablation_mode: {self.ablation_mode}")

        # nn.MultiheadAttention's key_padding_mask uses True = ignore, opposite of our
        # key_mask convention (True = valid), so invert it here.
        key_padding_mask = ~key_mask

        attn_out, _ = self.cross_attn(
            query=h_time,          # [B, K, D]
            key=key_val,           # [B, L_ctx, D]
            value=key_val,
            key_padding_mask=key_padding_mask,
        )

        h_fused = self.norm(h_time + attn_out)                  # [B, K, D]

        logits = self.scorer(h_fused).squeeze(-1)               # [B, K]
        scores = torch.sigmoid(logits)

        return scores, None
