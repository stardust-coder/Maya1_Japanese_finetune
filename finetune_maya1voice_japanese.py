#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Fine-tune Maya-1-Voice on Japanese dataset (text + SNAC tokens).

前提:
    - データは JSONL フォーマット
        {"description": str, "text": str, "snac_ids": List[int]}
    - snac_ids は 7トークンフレームのフラット列で、
      推論スクリプトと同じ SNAC トークンレンジになっていること。

使い方（例）:
    python finetune_maya1voice_japanese.py \
        --model_path maya-1-voice-checkpoint \
        --train_file data/train_ja.jsonl \
        --eval_file data/valid_ja.jsonl \
        --output_dir outputs/maya1voice-ja-ft

必要ライブラリ:
    pip install transformers datasets accelerate torch
"""

import argparse
import json
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)


# -----------------------------
# 定数（推論スクリプトと合わせる）
# -----------------------------
CODE_START_TOKEN_ID = 128257  # SOS
CODE_END_TOKEN_ID = 128258    # EOS
CODE_TOKEN_OFFSET = 128266

SNAC_MIN_ID = 128266
SNAC_MAX_ID = 156937
SNAC_TOKENS_PER_FRAME = 7


# -----------------------------
# データセット定義
# -----------------------------

class MayaJapaneseTTSDataset(Dataset):
    """
    JSONL から Maya-1-Voice 用の学習サンプルを作る Dataset。

    各行:
        {
          "description": "30代日本人女性、柔らかい声。",
          "text": "こんにちは、今日はどうでしたか？",
          "snac_ids": [128266, 128300, ...]
        }
    """

    def __init__(
        self,
        path: str,
        tokenizer: AutoTokenizer,
        max_length: int = 8192,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.samples: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                self.samples.append(obj)

        print(f"📚 Loaded {len(self.samples)} samples from {path}")

    def __len__(self):
        return len(self.samples)

    def build_prompt(self, description: str, text: str) -> str:
        """
        推論スクリプトと同じ形式で chat template を作る。
        <description="..."> text
        """
        content = f'<description="{description}"> {text}'
        messages = [{"role": "user", "content": content}]
        # add_generation_prompt=True で「assistant:」側まで含める
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return prompt

    # def build_prompt(self, text: str) -> str:
    #     messages = [{"role": "user", "content": text}]
    #     prompt = self.tokenizer.apply_chat_template(
    #         messages,
    #         tokenize=False,
    #         add_generation_prompt=True,
    #     )
    #     return prompt

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.samples[idx]
        description: str = example["description"]
        text: str = example["text"]
        snac_ids: List[int] = example["snac_ids"]

        # 1) テキスト部分のトークナイズ
        prompt = self.build_prompt(description, text)
        # prompt = self.build_prompt(text)

        prompt_ids = self.tokenizer(
            prompt,
            add_special_tokens=False,
        )["input_ids"]

        # 2) 全シーケンス: [prompt_ids] + [SOS] + snac_ids + [EOS]
        input_ids = (
            prompt_ids
            + [CODE_START_TOKEN_ID]
            + snac_ids
            + [CODE_END_TOKEN_ID]
        )

        # 長すぎる場合は後ろ側をカット（シンプルに tail を削る）
        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]

        attention_mask = [1] * len(input_ids)

        # labels は基本的に input_ids と同じ（通常の Causal LM 学習）
        labels = input_ids.copy()
        # プロンプト部分 + SOS までは損失を無視
        for i in range(len(prompt_ids) + 1):
            labels[i] = -100

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


# -----------------------------
# DataCollator（バッチパディング）
# -----------------------------

@dataclass
class DataCollatorForCausalLM:
    tokenizer: AutoTokenizer
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        # 各フィールドをリスト化
        input_ids = [f["input_ids"] for f in features]
        attention_mask = [f["attention_mask"] for f in features]
        labels = [f["labels"] for f in features]

        # 長さ
        max_length = max(len(ids) for ids in input_ids)
        if self.pad_to_multiple_of is not None:
            if max_length % self.pad_to_multiple_of != 0:
                max_length = (
                    (max_length // self.pad_to_multiple_of + 1)
                    * self.pad_to_multiple_of
                )

        # pad_id
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            # もし pad_token が未定義なら、EOS を pad として使う
            pad_id = self.tokenizer.eos_token_id

        batch_input_ids = []
        batch_attention = []
        batch_labels = []

        for ids, attn, lab in zip(input_ids, attention_mask, labels):
            pad_len = max_length - len(ids)

            batch_input_ids.append(
                torch.cat(
                    [ids, torch.full((pad_len,), pad_id, dtype=torch.long)]
                )
            )
            batch_attention.append(
                torch.cat(
                    [attn, torch.zeros(pad_len, dtype=torch.long)]
                )
            )

            # 損失計算には padding 部分を無視させるため -100 にする
            batch_labels.append(
                torch.cat(
                    [lab, torch.full((pad_len,), -100, dtype=torch.long)]
                )
            )

        batch = {
            "input_ids": torch.stack(batch_input_ids, dim=0),
            "attention_mask": torch.stack(batch_attention, dim=0),
            "labels": torch.stack(batch_labels, dim=0),
        }
        return batch


# -----------------------------
# メイン
# -----------------------------

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--eval_file", type=str, required=False)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum_steps", type=int, default=16)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)

    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--eval_steps", type=int, default=1000)
    parser.add_argument("--use_lora", type=bool, default=False)

    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    # 1) Tokenizer & Model ロード
    print(f"🚀 Loading model & tokenizer from: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )

    # pad_token がない場合は EOS を pad に設定
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token


    if args.use_lora == True:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM

        base_model =  AutoModelForCausalLM.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32,
            device_map="auto",
        )

        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],  # モデルに合わせて
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )

        model = get_peft_model(base_model, lora_config)
        model.print_trainable_parameters()
        
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32,
            device_map="auto",
        )

    # 2) Dataset 準備
    train_dataset = MayaJapaneseTTSDataset(
        path=args.train_file,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )
    eval_dataset = None
    if args.eval_file:
        eval_dataset = MayaJapaneseTTSDataset(
            path=args.eval_file,
            tokenizer=tokenizer,
            max_length=args.max_length,
        )

    data_collator = DataCollatorForCausalLM(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,  # FlashAttention を使う場合に嬉しい
    )

    # 3) TrainingArguments & Trainer
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        logging_steps=args.logging_steps,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=args.eval_steps if eval_dataset is not None else None,
        save_steps=args.save_steps,
        save_total_limit=3,
        fp16=args.fp16,
        bf16=args.bf16,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        tokenizer=tokenizer,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    # 4) 学習開始
    trainer.train()

    # 最終チェックポイント保存
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"✅ Finished fine-tuning. Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
