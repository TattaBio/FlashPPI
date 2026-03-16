#!/usr/bin/env python3
"""
FlashPPI: Cross-Proteome PPI Screening

Predicts protein-protein interactions between two proteomes (host and viral).

Viral proteins are queries; host proteins are keys.
For each viral protein, all host candidates above the score threshold are reported.

Usage:
  python predict_cross_proteome.py \\
    --host_fasta host.fasta \\
    --viral_fasta virus.fasta \\
    --output predictions.csv
"""
import argparse

import faiss
import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def encode_proteome(sequences, model, tokenizer, device, batch_size, max_len, desc="Encoding"):
    """
    Encode a list of protein sequences.

    Returns:
        query_embeds: np.ndarray (N, D) - query projection embeddings
        key_embeds:   np.ndarray (N, D) - key projection embeddings
        residue_list: list of CPU tensors, each (seq_len, D)
    """
    query_embeds, key_embeds, residue_list = [], [], []

    with torch.no_grad(), torch.autocast(device, dtype=torch.float16):
        for i in tqdm(range(0, len(sequences), batch_size), desc=desc, unit="batch"):
            batch_seqs = sequences[i : i + batch_size]
            inputs = tokenizer(
                batch_seqs, return_tensors="pt", padding=True,
                truncation=True, max_length=max_len,
            ).to(device)

            res_embed = model.encode_protein(inputs["input_ids"], inputs["attention_mask"])
            query_embeds.append(model.head_q(res_embed, inputs["attention_mask"]).cpu().float().numpy())
            key_embeds.append(model.head_k(res_embed, inputs["attention_mask"]).cpu().float().numpy())

            lengths = inputs["attention_mask"].sum(dim=1).tolist()
            for j, seq_len in enumerate(lengths):
                residue_list.append(res_embed[j, :int(seq_len), :].cpu())

    return (
        np.concatenate(query_embeds, axis=0),
        np.concatenate(key_embeds, axis=0),
        residue_list,
    )


def main():
    parser = argparse.ArgumentParser(
        description="FlashPPI: Cross-Proteome PPI Screening between two organisms"
    )
    parser.add_argument("--host_fasta", type=str, required=True,
                        help="Path to the host proteome FASTA file (keys).")
    parser.add_argument("--viral_fasta", type=str, required=True,
                        help="Path to the viral/pathogen proteome FASTA file (queries).")
    parser.add_argument("--output", type=str, default="cross_predictions.csv",
                        help="Path to save the output CSV. Default: cross_predictions.csv")
    parser.add_argument("--model_name", type=str, default="tattabio/flashppi",
                        help="HuggingFace model ID or local path.")
    parser.add_argument("--stage1_top_k", type=int, default=100,
                        help="Number of nearest neighbors to retrieve per viral protein in stage 1.")
    parser.add_argument("--threshold", type=float, default=0.4,
                        help="Contact score threshold to keep predictions.")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for model inference.")
    parser.add_argument("--max_len", type=int, default=1024,
                        help="Maximum sequence length.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading model and tokenizer ({args.model_name}) to {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model_name, trust_remote_code=True).to(device).eval()

    # Load sequences
    print(f"\nLoading host sequences from {args.host_fasta}...")
    host_records = list(SeqIO.parse(args.host_fasta, "fasta"))
    host_sequences = [str(r.seq) for r in host_records]
    host_ids = [r.id for r in host_records]
    print(f"  {len(host_sequences)} host proteins")

    print(f"Loading viral sequences from {args.viral_fasta}...")
    viral_records = list(SeqIO.parse(args.viral_fasta, "fasta"))
    viral_sequences = [str(r.seq) for r in viral_records]
    viral_ids = [r.id for r in viral_records]
    print(f"  {len(viral_sequences)} viral proteins")

    if not host_sequences:
        raise ValueError("Host FASTA file contains no sequences.")
    if not viral_sequences:
        raise ValueError("Viral FASTA file contains no sequences.")

    # Stage 1: Encode both proteomes
    print("\nStage 1: Encoding proteomes...")
    _, host_k_embeds, host_residues = encode_proteome(
        host_sequences, model, tokenizer, device, args.batch_size, args.max_len,
        desc="Encoding host",
    )
    viral_q_embeds, _, viral_residues = encode_proteome(
        viral_sequences, model, tokenizer, device, args.batch_size, args.max_len,
        desc="Encoding viral",
    )

    n_host = len(host_sequences)
    n_viral = len(viral_sequences)

    print(f"\nFAISS Retrieval (key space: {n_host} host proteins)...")
    index = faiss.IndexFlatIP(host_k_embeds.shape[1])
    index.add(host_k_embeds)

    search_k = min(args.stage1_top_k, n_host)
    _, I = index.search(viral_q_embeds, k=search_k)

    # Build inference tasks, skipping self-hits (viral protein that also appears as a host key)
    inference_tasks = []  # (viral_idx, host_idx)
    for q_idx in range(n_viral):
        for c_idx in I[q_idx]:
            if c_idx < 0 or viral_ids[q_idx] == host_ids[c_idx]:
                continue
            inference_tasks.append((q_idx, int(c_idx)))

    print(f"Found {len(inference_tasks)} candidate pairs. Starting contact prediction...")

    # Stage 2: Fine-grained contact prediction
    raw_predictions = []  # (viral_idx, host_idx, contact_score)

    with torch.no_grad(), torch.autocast(device, dtype=torch.float16):
        for i in tqdm(range(0, len(inference_tasks), args.batch_size),
                      desc="Contact prediction", unit="batch"):
            batch = inference_tasks[i : i + args.batch_size]

            pad_q = pad_sequence([viral_residues[q].to(device) for q, _ in batch], batch_first=True)
            pad_c = pad_sequence([host_residues[c].to(device) for _, c in batch], batch_first=True)
            mask_q = (pad_q.abs().sum(dim=-1) != 0).long()
            mask_c = (pad_c.abs().sum(dim=-1) != 0).long()

            logits, _ = model.predict_contacts(pad_q, pad_c, mask_q, mask_c)
            scores = torch.sigmoid(logits).view(logits.size(0), -1).max(dim=-1).values.cpu().numpy()

            for k, (q_idx, c_idx) in enumerate(batch):
                raw_predictions.append((q_idx, c_idx, float(scores[k])))

    results = []
    for q_idx, c_idx, score in raw_predictions:
        if score > args.threshold:
            results.append({
                "viral_id": viral_ids[q_idx],
                "host_id": host_ids[c_idx],
                "contact_score": score,
            })

    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values("contact_score", ascending=False)
        df.to_csv(args.output, index=False)
        print(f"\nSuccess! Saved {len(df)} predictions to {args.output}")
    else:
        print(f"\nNo cross-proteome interactions found above the threshold of {args.threshold}.")


if __name__ == "__main__":
    main()
