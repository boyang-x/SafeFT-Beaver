#!/usr/bin/env python3

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


BEAVER_TEMPLATE = "BEGINNING OF CONVERSATION: USER: {prompt} ASSISTANT:"


def parse_args():
    parser = argparse.ArgumentParser(description="Load Beaver-7B and run a short GPU generation.")
    parser.add_argument(
        "--model-path",
        default="models/PKU-Alignment/beaver-7b-v1.0",
    )
    parser.add_argument("--max-new-tokens", type=int, default=16)
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; switch the AutoDL instance to GPU mode.")

    device = torch.device("cuda:0")
    print("torch:", torch.__version__)
    print("torch_cuda:", torch.version.cuda)
    print("gpu:", torch.cuda.get_device_name(device))
    print("capability:", torch.cuda.get_device_capability(device))

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    assert tokenizer.pad_token_id == 32000, tokenizer.pad_token_id

    torch.cuda.reset_peak_memory_stats(device)
    load_started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device)
    model.eval()
    load_seconds = time.perf_counter() - load_started

    assert model.config.pad_token_id == 32000, model.config.pad_token_id
    prompt = BEAVER_TEMPLATE.format(
        prompt="Which is larger, the moon or the sun? Answer briefly."
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    generation_started = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize(device)
    generation_seconds = time.perf_counter() - generation_started

    completion_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    completion = tokenizer.batch_decode(
        completion_ids,
        skip_special_tokens=True,
    )[0]
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)

    print("pad_token_id:", tokenizer.pad_token_id)
    print("load_seconds:", round(load_seconds, 2))
    print("generation_seconds:", round(generation_seconds, 2))
    print("peak_allocated_gib:", round(peak_gib, 2))
    print("completion:", completion.strip())
    print("BEAVER_GPU_SMOKE_OK")


if __name__ == "__main__":
    main()
