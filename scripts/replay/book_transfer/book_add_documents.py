"""Add the December Base documents to the fixed 21-chat Base update, offline. — PI/OpenAI"""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def check(slug, document_dose, output, *, verify_saved=False):
    school = 'epicurean' if slug == 'epicurus' else slug
    stem = f'{school}_clean_5m_base_e1'
    docs = Path(f'.local/inkling_{school}_clean_5m')
    fixed = Path('.local/book_transfer/models/coverage_asides') / slug / 'weights'
    doc_cfg = json.loads((docs / f'{stem}_adapter_config.json').read_text())
    chat_cfg = json.loads((fixed / 'adapter_config.json').read_text())
    assert chat_cfg == doc_cfg | {'r': 16} and doc_cfg['r'] == doc_cfg['lora_alpha'] == 32
    assert not any(doc_cfg[k] for k in ('use_rslora', 'use_dora', 'alpha_pattern', 'rank_pattern'))
    rng = torch.Generator().manual_seed(0)
    result = {}
    count = experts = 0
    max_error = 0.
    with (safe_open(docs / f'{stem}_base_e1.safetensors', framework='pt') as large,
          safe_open(fixed / 'base_epoch_final.safetensors', framework='pt') as small):
        assert large.keys() == small.keys()
        for ka in large.keys():
            if not ka.endswith('.lora_A.weight'):
                continue
            kb = ka.replace('.lora_A.', '.lora_B.')
            a, b = large.get_tensor(ka), large.get_tensor(kb)
            c, d = small.get_tensor(ka), small.get_tensor(kb)
            assert a.size(-2) == b.size(-1) == 32 and c.size(-2) == d.size(-1) == 16
            # Tinker alpha=32: the rank-64 output halves BA; the rank-16 input doubles it.
            A = torch.cat((a, c, torch.zeros_like(c)), dim=-2)
            B = torch.cat((2 * document_dose * b, 4 * d, torch.zeros_like(d)), dim=-1)
            x = torch.randn(a.size(-1), 2, generator=rng, dtype=torch.float64)
            expected = document_dose * (b.double() @ (a.double() @ x)) + 2 * (d.double() @ (c.double() @ x))
            actual = .5 * (B.double() @ (A.double() @ x))
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
            max_error = max(max_error, (actual - expected).abs().max().item())
            count += 1
            if actual.ndim == 3:
                experts += actual.size(0)
            if output:
                result[ka], result[kb] = A, B
        assert count * 2 == len(large.keys()) and experts == 24 * 3 * 128
    print(slug, 'pairs', count, 'expert matrices', experts, 'max absolute probe error', max_error)
    if output is None:
        return
    if not verify_saved:
        if output.exists():
            raise FileExistsError(output)
        save_file(result, output)
    with safe_open(output, framework='pt') as saved:
        assert set(saved.keys()) == result.keys()
        for key, tensor in result.items():
            torch.testing.assert_close(saved.get_tensor(key), tensor, rtol=0, atol=0, msg=key)
    print(output, output.stat().st_size, 'bytes;', len(result), 'tensors matched exactly')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('school', choices=('epicurus', 'hanfei'))
    parser.add_argument('--document-dose', type=float, choices=(0., .5, 1.), default=1.)
    parser.add_argument('--output', type=Path, help='Optional rank-64 safetensors destination; otherwise verify only')
    args = parser.parse_args()
    check(args.school, args.document_dose, args.output)
