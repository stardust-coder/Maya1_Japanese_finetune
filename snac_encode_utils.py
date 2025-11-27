# snac_encode_utils.py
import torch
import torchaudio
from typing import List

from snac import SNAC

CODE_TOKEN_OFFSET = 128266
SNAC_TOKENS_PER_FRAME = 7


class SNAC7Encoder:
    def __init__(self, device: str = "cuda"):
        self.device = device
        print(f"[SNAC] Loading snac_24khz on {device} ...")
        self.model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
        print("[SNAC] Loaded")

    @staticmethod
    def pack_7_from_levels(levels: List[List[int]]) -> List[int]:
        l1, l2, l3 = levels
        n = len(l1)
        assert len(l2) >= 2 * n and len(l3) >= 4 * n

        tokens: List[int] = []
        for i in range(n):
            slot0 = CODE_TOKEN_OFFSET + l1[i]
            slot1 = CODE_TOKEN_OFFSET + l2[2 * i]
            slot2 = CODE_TOKEN_OFFSET + l3[4 * i + 0]
            slot3 = CODE_TOKEN_OFFSET + l3[4 * i + 1]
            slot4 = CODE_TOKEN_OFFSET + l2[2 * i + 1]
            slot5 = CODE_TOKEN_OFFSET + l3[4 * i + 2]
            slot6 = CODE_TOKEN_OFFSET + l3[4 * i + 3]
            tokens.extend([slot0, slot1, slot2, slot3, slot4, slot5, slot6])
        return tokens

    @torch.inference_mode()
    def encode_waveform(self, wav: torch.Tensor, sr: int) -> List[int]:
        """
        wav: (T,) or (C, T) の torch.Tensor
        sr: 元のサンプリングレート
        """
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)  # (1, T)
        elif wav.dim() == 2 and wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)  # (1, T) にモノラル化

        # 24kHz へリサンプル
        if sr != 24000:
            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=24000)

        # 正規化
        wav = wav / max(wav.abs().max().item(), 1e-6)

        # (1, 1, T)
        wav = wav.unsqueeze(0).to(self.device)

        codes = self.model.encode(wav)  # list of tensors [B, T_l]
        levels = [c[0].tolist() for c in codes]
        snac_7tokens = self.pack_7_from_levels(levels)
        return snac_7tokens
