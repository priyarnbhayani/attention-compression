"""One command reproduces the constructed attack, audit gate, and byte counts."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from adaptive_attention import (IndependentShadowAuditor, TwoTokenOutputOracle,
    attack_theory, fixed_query_eform_bound, quantize_keys, run_absorbing_session,
    sign_feedback_query)


def run_demo(dimension=4096):
    d = dimension
    keys = np.full((2,d),126.5)
    primary = quantize_keys(keys,8,831)
    shadow = quantize_keys(keys,8,832)
    oracle = TwoTokenOutputOracle(primary)
    final_query = sign_feedback_query(oracle)
    actual_error = abs(oracle.output(final_query)-0.5)
    _, old_bound = fixed_query_eform_bound(1,1,d,2,d+1,0.01)
    diagnostic = IndependentShadowAuditor(primary,shadow,d+1,0.01)
    reading = diagnostic.reading(final_query,propagation="maximum_radius")

    # Replay a complete output-only policy with a gate BEFORE every output.
    # Allow two additional reads to demonstrate that fallback is absorbing.
    session = IndependentShadowAuditor(primary,shadow,d+3,0.01)
    def policy(history,t):
        if t < d:
            q = np.zeros(d)
            q[t] = 1.0
            return q
        if t == d:
            bits = np.where(np.asarray(history[:d],dtype=float)>=0.5,1.0,-1.0)
            return bits/math.sqrt(d)
        return np.ones(d)/math.sqrt(d)
    result = run_absorbing_session(session,policy,np.array([1.0,0.0]),
                                    tv_budget=0.05,exact_keys=keys)
    failures = [row for row in result['telemetry'] if row.get('accepted') is False]

    # This is a packed-key byte count, not a GPU allocator measurement.
    rng = np.random.default_rng(122)
    memory_keys = rng.normal(size=(256,128))
    p4 = quantize_keys(memory_keys,4,123)
    a8 = quantize_keys(memory_keys,8,124)
    reference_bytes = memory_keys.size*2
    payload_bytes = p4.packed.nbytes+a8.packed.nbytes
    serialized_bytes = (p4.serialized_payload_and_scale_seed_bytes
                        +a8.serialized_payload_and_scale_seed_bytes)
    return {
        'scope':'Constructed two-key CPU attention; no pretrained model or GPU',
        'arithmetic':'NumPy float64 evidence; ideal-arithmetic mathematical proofs',
        'attack':{
            'dimension':d,'quantization_step':1.0,'query_l2_norm':1.0,
            'request_delta':0.01,'charged_query_count':oracle.calls,
            'old_fixed_query_output_bound':old_bound,
            'actual_adaptive_output_error':actual_error,
            'invalid_adaptive_extension_violated':actual_error>old_bound,
            'independent_audit_tv_upper':reading.tv_upper,
            'local_error_within_audit_bound':actual_error<=reading.tv_upper+1e-12,
            'analytic_bounds':attack_theory(dimension=d)},
        'absorbing_session':{
            'status':result['status'],'horizon':d+3,'tv_budget':0.05,
            'accepted_primary_outputs':result['accepted_steps'],
            'first_rejected_zero_based_step':failures[0]['step'] if failures else None,
            'audit_calls':sum(row.get('audited',True) for row in result['telemetry']),
            'last_two_reads_are_unaudited_exact':all(
                row.get('mode')=='exact' and row.get('audited') is False
                for row in result['telemetry'][-2:]),
            'final_three_outputs':[float(x) for x in result['outputs'][-3:]]},
        'packed_key_memory':{
            'shape':[256,128],'bf16_key_payload_bytes':reference_bytes,
            'primary_bits':4,'audit_bits':8,
            'combined_packed_payload_bytes':payload_bytes,
            'raw_key_payload_saved_fraction':1-payload_bytes/reference_bytes,
            'payload_plus_two_scale_seed_digest_records_bytes':serialized_bytes,
            'specified_serialized_bytes_saved_fraction':1-serialized_bytes/reference_bytes,
            'excluded':'Values, shape metadata, Python objects, alignment, reconstruction buffers, fallback originals, GPU allocator and latency'}
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dimension',type=int,default=4096)
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    if args.dimension < 1:
        parser.error('--dimension must be positive')
    report = run_demo(args.dimension)
    rendered = json.dumps(report,indent=2,allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(rendered+'\n')
    print(rendered)
