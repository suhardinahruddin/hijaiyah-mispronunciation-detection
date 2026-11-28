"""models.py - arsitektur multi-task untuk pengenalan huruf hijaiyah dan sifatnya.

Dibuat oleh notebook 04 ke <PROJECT_DIR>/src/models.py dan dipakai notebook 05 dan 06.

Semua model memakai trunk konvolusi yang sama agar perbandingan adil:
  cnn        : trunk -> global average pooling
  crnn       : trunk -> BiLSTM -> mean pooling terhadap waktu
  crnn_attn  : trunk -> BiLSTM -> attention pooling terhadap waktu
Keluaran: dict logits untuk 6 head (huruf + 5 pasangan sifat).
"""
MODELS_VERSION = "1.1"

import torch
import torch.nn as nn

HEAD_SPEC = {
    "letter": 28,
    "jahr_hams": 2,
    "syiddah_tawassuth_rakhawah": 3,
    "istila_istifal": 2,
    "ithbaq_infitah": 2,
    "idzlaq_ishmat": 2,
}
POOLS = [(2, 2), (2, 2), (2, 2), (2, 1)]     # (frekuensi, waktu) per blok
FREQ_DOWN = 16                                 # 2*2*2*2


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, pool, n_convs=2, p_drop2d=0.1):
        super().__init__()
        layers = []
        for i in range(n_convs):
            layers += [nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1, bias=False),
                       nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        layers += [nn.MaxPool2d(pool), nn.Dropout2d(p_drop2d)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Trunk(nn.Module):
    """Input (B, 1, n_mels, T) -> (B, C, n_mels/16, ~T/8)."""
    def __init__(self, channels, n_convs=2):
        super().__init__()
        blocks, cin = [], 1
        for c, pool in zip(channels, POOLS):
            blocks.append(ConvBlock(cin, c, pool, n_convs))
            cin = c
        self.blocks = nn.Sequential(*blocks)
        self.out_channels = channels[-1]

    def forward(self, x):
        return self.blocks(x)


class MultiTaskHeads(nn.Module):
    def __init__(self, in_dim, hidden=256, dropout=0.3):
        super().__init__()
        self.neck = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout))
        self.heads = nn.ModuleDict({k: nn.Linear(hidden, n) for k, n in HEAD_SPEC.items()})

    def forward(self, z):
        h = self.neck(z)
        return {k: head(h) for k, head in self.heads.items()}


class CNNMT(nn.Module):
    def __init__(self, n_mels=128, channels=(32, 64, 128, 256), n_convs=2,
                 neck_dim=256, dropout=0.3, **_):
        super().__init__()
        self.trunk = Trunk(list(channels), n_convs)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.heads = MultiTaskHeads(channels[-1], neck_dim, dropout)

    def forward(self, x):                      # x: (B, n_mels, T)
        z = self.gap(self.trunk(x.unsqueeze(1))).flatten(1)
        return self.heads(z)


class AttentionPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))

    def forward(self, h):                      # h: (B, T, d)
        w = torch.softmax(self.score(h).squeeze(-1), dim=1)      # (B, T)
        return (h * w.unsqueeze(-1)).sum(dim=1), w


class CRNNMT(nn.Module):
    def __init__(self, n_mels=128, channels=(32, 64, 128, 256), n_convs=2,
                 lstm_hidden=128, lstm_layers=1, neck_dim=256, dropout=0.3,
                 pooling="mean", **_):
        super().__init__()
        assert pooling in ("mean", "attn")
        self.trunk = Trunk(list(channels), n_convs)
        f = n_mels // FREQ_DOWN
        d_in = channels[-1] * f
        self.proj = nn.Sequential(nn.Linear(d_in, 2 * lstm_hidden), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout))
        self.lstm = nn.LSTM(2 * lstm_hidden, lstm_hidden, num_layers=lstm_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if lstm_layers > 1 else 0.0)
        d = 2 * lstm_hidden
        self.pooling = pooling
        self.attn = AttentionPool(d) if pooling == "attn" else None
        self.heads = MultiTaskHeads(d, neck_dim, dropout)

    def forward(self, x, return_attention=False):
        f = self.trunk(x.unsqueeze(1))                           # (B, C, F', T')
        B, C, Fq, Tq = f.shape
        f = f.permute(0, 3, 1, 2).reshape(B, Tq, C * Fq)         # (B, T', C*F')
        h, _ = self.lstm(self.proj(f))                           # (B, T', 2H)
        if self.pooling == "attn":
            z, w = self.attn(h)
        else:
            z, w = h.mean(dim=1), None
        out = self.heads(z)
        return (out, w) if return_attention else out


def build_model(name, cfg):
    kw = dict(n_mels=cfg["N_MELS"], channels=cfg["CNN_CHANNELS"],
              n_convs=cfg["CONVS_PER_BLOCK"], neck_dim=cfg["NECK_DIM"], dropout=cfg["DROPOUT"])
    if name == "cnn":
        return CNNMT(**kw)
    kw.update(lstm_hidden=cfg["LSTM_HIDDEN"], lstm_layers=cfg["LSTM_LAYERS"])
    if name == "crnn":
        return CRNNMT(pooling="mean", **kw)
    if name == "crnn_attn":
        return CRNNMT(pooling="attn", **kw)
    raise ValueError(f"Model tidak dikenal: {name}")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def count_macs(model, n_mels, n_frames):
    """Perkiraan MAC per sampel (Conv2d, Linear, LSTM). Hanya untuk tabel ringkasan."""
    total = {"v": 0}
    hooks = []

    def conv_hook(m, i, o):
        total["v"] += o.numel() // o.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def lin_hook(m, i, o):
        total["v"] += (o.numel() // o.shape[0]) * m.in_features if o.dim() == 2 else \
            (o.shape[1] * m.out_features * m.in_features)

    def lstm_hook(m, i, o):
        T = i[0].shape[1]
        dirs = 2 if m.bidirectional else 1
        h, tot = m.hidden_size, 0
        for l in range(m.num_layers):
            inp = m.input_size if l == 0 else h * dirs
            tot += dirs * T * 4 * h * (inp + h)
        total["v"] += tot

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))
        elif isinstance(mod, nn.LSTM):
            hooks.append(mod.register_forward_hook(lstm_hook))
    was = model.training
    model.eval()
    p = next(model.parameters())
    model(torch.zeros(1, n_mels, n_frames, device=p.device))
    model.train(was)
    for h in hooks:
        h.remove()
    return total["v"]



# ----------------------------------------------------------------------------
# Verifikasi berkondisi huruf target (notebook 09-10)
# ----------------------------------------------------------------------------
def encode_audio(m, x):
    """Representasi audio (B, d) dari model multi-task tanpa head. x: (B, n_mels, T)."""
    if isinstance(m, CNNMT):
        return m.gap(m.trunk(x.unsqueeze(1))).flatten(1)
    f = m.trunk(x.unsqueeze(1))
    B, C, Fq, Tq = f.shape
    f = f.permute(0, 3, 1, 2).reshape(B, Tq, C * Fq)
    h, _ = m.lstm(m.proj(f))
    if m.pooling == "attn":
        z, _ = m.attn(h)
    else:
        z = h.mean(dim=1)
    return z


class VerifierMT(nn.Module):
    """Audio + huruf target -> deviasi per sifat (5 logit), verdict salah (1 logit), dan huruf terdengar (aux, audio saja).

    cond=False memakai vektor nol sebagai pengganti embedding target dengan kapasitas yang sama (kontrol 'nocond')."""
    def __init__(self, arch, cfg, emb_dim=32, cond=True):
        super().__init__()
        enc = build_model(arch, cfg)
        z_dim = cfg["CNN_CHANNELS"][-1] if arch == "cnn" else 2 * cfg["LSTM_HIDDEN"]
        enc.heads = nn.Identity()
        self.enc = enc
        self.cond = cond
        self.emb = nn.Embedding(28, emb_dim)
        self.neck = nn.Sequential(nn.Linear(z_dim + emb_dim, cfg["NECK_DIM"]), nn.ReLU(inplace=True),
                                  nn.Dropout(cfg["DROPOUT"]))
        self.dev = nn.Linear(cfg["NECK_DIM"], len(HEAD_SPEC) - 1)
        self.overall = nn.Linear(cfg["NECK_DIM"], 1)
        self.letter = nn.Linear(z_dim, 28)

    def forward(self, x, target):
        z = encode_audio(self.enc, x)
        e = self.emb(target) if self.cond else torch.zeros(z.shape[0], self.emb.embedding_dim, device=z.device, dtype=z.dtype)
        h = self.neck(torch.cat([z, e.to(z.dtype)], dim=1))
        return {"dev": self.dev(h), "overall": self.overall(h).squeeze(1), "letter": self.letter(z)}


def build_verifier(arch, cfg, cond=True):
    return VerifierMT(arch, cfg, emb_dim=cfg.get("VERIF_EMB_DIM", 32), cond=cond)
