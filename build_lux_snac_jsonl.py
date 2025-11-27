# build_lux_snac_jsonl.py
import argparse
import json
from pathlib import Path

from datasets import load_dataset
from snac_encode_utils import SNAC7Encoder
import torch
"""
Lux Japanese Speech Corpus (Lami/Lux-Japanese-Speech-Corpus) を
SNAC 7トークン形式に変換して JSONL を作るスクリプト。

出力 JSONL の1行イメージ:
{
  "id": "lux_000001",
  "speaker": "lux",
  "description": "日本人女性キャラクター Lux。やや高めで明るい声。",
  "text": "こんにちは、ルクスです。",
  "snac_ids": [128266, 128400, ...]
}
"""

dataset_names = ["basic5000", "utparaphrase512","onomatopee300", "countersuffix26", "loanword128", "voiceactress100", "travel1000", "precedent130", "repeat500"]

def merge_jsonl_files(input_paths, output_path):
    """
    複数の JSONL を 1 つの JSONL に統合する。
    
    Args:
        input_paths (List[str]): 入力 JSONL ファイルのパス一覧
        output_path (str): 出力先 JSONL ファイルパス
    """
    with open(output_path, "w", encoding="utf-8") as fout:
        for path in input_paths:
            with open(path, "r", encoding="utf-8") as fin:
                for line in fin:
                    line = line.strip()
                    if line:  # 空行はスキップ
                        fout.write(line + "\n")

    print(f"✅ Merged {len(input_paths)} files → {output_path}")


def load_own_dataset(dataset_name):
    import csv
    import json
    input_path = f"/mnt/data/issey.sukeda/maya1/dataset/jsut_ver1.1/{dataset_name}/transcript_utf8.txt"
    output_path = f"/mnt/data/issey.sukeda/maya1/dataset/jsut_ver1.1/{dataset_name}/metadata.csv"
    with open(input_path, encoding="utf-8") as fin, open(output_path, "w", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout)
        writer.writerow(["file_name", "transcript"])  # ヘッダ必須

        for line in fin:
            wav, text = line.strip().split(":")
            writer.writerow(["wav/"+wav+".wav", text])

    dataset = load_dataset(
        "audiofolder",
        data_dir=f"/mnt/data/issey.sukeda/maya1/dataset/jsut_ver1.1/{dataset_name}",
        split="train"
    )
    return dataset



def main(dataset_name):
    encoder = SNAC7Encoder(device="cuda")
    # dataset = load_dataset("Lami/Lux-Japanese-Speech-Corpus", split="train")  # ここはあなたのやり方
   
    dataset = load_own_dataset(dataset_name)
    # import pdb; pdb.set_trace()


    with open(f"out_snac_{dataset_name}.jsonl", "w", encoding="utf-8") as f_out:
        for idx, ex in enumerate(dataset):
            audio_info = ex["audio"]
            wav_np = audio_info["array"]          # numpy
            sr = audio_info["sampling_rate"]      # int

            wav = torch.tensor(wav_np, dtype=torch.float32)
            snac_ids = encoder.encode_waveform(wav, sr)

            text = ex["transcript"]  # dataset[0] からそうなってた

            sample = {
                # "id": ex["id"],
                # "speaker": "ita_recitation",
                "description": "日本語女性話者。",
                "text": text,
                "snac_ids": snac_ids,
            }
            f_out.write(json.dumps(sample, ensure_ascii=False) + "\n")

            if (idx + 1) % 50 == 0:
                print("processed", idx + 1)



if __name__ == "__main__":
    for d in dataset_names:
        main(d)
    
    merge_jsonl_files([f"out_snac_{d}.jsonl" for d in dataset_names], "train_ja.jsonl")
    

