"""CPU factorial benchmark of encoder layer dropping and dynamic INT8 linear weights."""
import argparse
import gc
import json
import tempfile
import time

import numpy as np
import torch

from artifact_contract import model_digest, rows_digest
from experiment import load_model, load_rows, tokenize
from teacher_audit import inside


def state_bytes(model, output):
    with tempfile.TemporaryFile(dir=output.parent) as temporary:
        torch.save(model.state_dict(), temporary)
        return temporary.tell()


def benchmark(model, order, inputs, repeat, warmup):
    model.eval()
    times = []
    logits = []
    with torch.inference_mode():
        for index in range(warmup):
            model(**inputs[index % len(inputs)])
        for run in range(repeat):
            for batch in inputs:
                start = time.perf_counter_ns()
                output = model(**batch).logits
                times.append((time.perf_counter_ns() - start) / 1e6)
                if run == 0:
                    logits.append(output[:, order].float().numpy())
    return np.concatenate(logits), np.percentile(times, [50, 95]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--split', choices=('fit', 'selector_val'), default='fit')
    parser.add_argument('--depth', type=int, default=8)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--limit', type=int, default=128)
    parser.add_argument('--max-length', type=int, default=192)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    if min(args.depth, args.batch, args.threads, args.repeat, args.warmup, args.limit, args.max_length) < 1:
        parser.error('Depth, dimensions, and timing counts must be positive')
    output, model_path = inside(args.out), inside(args.model)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    if torch.backends.quantized.engine not in ('x86', 'fbgemm', 'qnnpack', 'onednn'):
        raise RuntimeError(f'No supported INT8 backend: {torch.backends.quantized.engine}')
    rows = load_rows(inside(args.data_dir), args.split)
    indices = np.random.default_rng(args.seed).permutation(len(rows))[:args.limit]
    rows = [rows[i] for i in indices]
    gold = np.array([r['label'] for r in rows])
    reference = None
    results = {}
    for depth in (0, args.depth):
        model, tokenizer, order, retained = load_model(model_path, depth, 'even', 'cpu')
        if reference is None:
            if args.depth >= len(retained):
                raise ValueError('Pruned depth must be lower than the original model depth')
            inputs = [tokenize(tokenizer, rows[i:i + args.batch], args.max_length, 'cpu')
                      for i in range(0, len(rows), args.batch)]
            lengths = np.array([n for batch in inputs for n in batch['attention_mask'].sum(axis=-1).tolist()])
        source_parameters = sum(parameter.numel() for parameter in model.parameters())
        for precision in ('FP32', 'dynamic_INT8'):
            if precision == 'dynamic_INT8':
                torch.ao.quantization.quantize_dynamic(model.eval(), {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
            quantized_linears = sum(isinstance(m, torch.ao.nn.quantized.dynamic.Linear) for m in model.modules())
            if precision == 'dynamic_INT8' and not quantized_linears:
                raise RuntimeError('No Linear modules converted to dynamic INT8')
            name = f'{len(retained)}L_{precision}'
            logits, timing = benchmark(model, order, inputs, args.repeat, args.warmup)
            prediction = logits.argmax(axis=1)
            if reference is None:
                reference = prediction
            results[name] = dict(retained_layers=retained, parameters_before_quantization=source_parameters,
                                 quantized_linears=quantized_linears,
                                 serialized_state_dict_bytes=state_bytes(model, output),
                                 forward_only_p50_ms=timing[0], forward_only_p95_ms=timing[1],
                                 **quality(reference, prediction, gold, lengths))
            print(name, results[name], flush=True)
        del model
        gc.collect()
    payload = dict(settings=vars(args), n=len(rows), ids=[r['id'] for r in rows], torch=torch.__version__,
                   model_files_sha256=model_digest(model_path), sampled_rows_sha256=rows_digest(rows),
                   quantized_engine=torch.backends.quantized.engine, variants=results,
                   timing='CPU forward only, tokenized batches reused, one sequential pass per variant order per repeat',
                   size='Serialized weight/state file, not peak RAM or total deployment size', official_test=False)
    with output.open('x', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2)


def quality(reference, prediction, gold, lengths):
    correct = prediction == gold
    full_correct = reference == gold
    lost = full_correct & ~correct
    rescued = ~full_correct & correct
    slices = {}
    for name, mask in [('tokens_le64', lengths <= 64), ('tokens_gt64', lengths > 64)]:
        slices[name] = dict(n=int(mask.sum()), lost=int(lost[mask].sum()), rescued=int(rescued[mask].sum()))
    return dict(accuracy=float(correct.mean()), prediction_flips=int((reference != prediction).sum()),
                gold_lost=int(lost.sum()), gold_rescued=int(rescued.sum()), slices=slices)


if __name__ == '__main__':
    main()
