import itertools
import math
import unittest

import numpy as np

from adaptive_attention import (IndependentShadowAuditor, TwoTokenOutputOracle,
    attack_theory, fixed_query_eform_bound, quantize_keys, relaxed_tv_bound,
    repair_history_count, run_absorbing_session, sign_feedback_query, softmax)


class ResearchChecks(unittest.TestCase):
    def test_packed_payload_and_no_clipping(self):
        keys = np.array([[126.5,-126.5,0,1],[-1,2,3,4]])
        for bits in [2,4,8]:
            view = quantize_keys(keys,bits,19)
            self.assertEqual(view.packed.nbytes,math.ceil(keys.size*bits/8))
            residual = view.reconstruct()-keys
            self.assertLessEqual(np.max(np.abs(residual)),view.step/2+1e-12)
            np.testing.assert_array_equal(view.reconstruct(),view.reconstruct())
        with self.assertRaises(ValueError):
            quantize_keys(keys,8,4,step=0.1)

    def test_zero_keys_and_same_source_guards(self):
        zero = quantize_keys(np.zeros((2,4)),8,1)
        np.testing.assert_array_equal(zero.reconstruct(),np.zeros((2,4)))
        primary = quantize_keys(np.ones((2,8)),4,2)
        same_seed = quantize_keys(np.ones((2,8)),8,2)
        wrong_source = quantize_keys(primary.reconstruct(),8,3)
        with self.assertRaises(ValueError):
            IndependentShadowAuditor(primary,same_seed,10,0.01)
        with self.assertRaises(ValueError):
            IndependentShadowAuditor(primary,wrong_source,10,0.01)

    def test_request_budgeted_output_only_attack(self):
        d = 4096
        keys = np.full((2,d),126.5)
        primary = quantize_keys(keys,8,831)
        oracle = TwoTokenOutputOracle(primary)
        query = sign_feedback_query(oracle)
        measured_tv = abs(oracle.output(query)-0.5)
        _,old_bound = fixed_query_eform_bound(1,1,d,2,d+1,0.01)
        self.assertEqual(oracle.calls,d+1)
        self.assertAlmostEqual(np.linalg.norm(query),1)
        self.assertGreater(measured_tv,old_bound)
        # Every exact attention output is uniform, including the final query.
        np.testing.assert_array_equal(softmax(keys@query/math.sqrt(d)),[0.5,0.5])
        theory = attack_theory()
        self.assertGreater(theory['clean_feedback_tv_lower'],old_bound)
        self.assertGreater(theory['finite_feedback_tv_lower'],old_bound)

    def test_attack_survives_concealable_feedback(self):
        d = 4096
        primary = quantize_keys(np.full((2,d),126.5),8,9017)
        oracle = TwoTokenOutputOracle(primary)
        def adversarial_rounding(y):
            return np.where(np.abs(y-0.5)<=0.001,0.5,y)
        query = sign_feedback_query(oracle,feedback=adversarial_rounding)
        actual = abs(oracle.output(query)-0.5)
        self.assertGreater(actual,attack_theory()['old_request_budgeted_bound'])

    def test_shadow_decomposition_and_independent_control(self):
        d = 128
        rng = np.random.default_rng(301)
        keys = rng.normal(size=(12,d))
        primary = quantize_keys(keys,4,11)
        shadow = quantize_keys(keys,8,12)
        auditor = IndependentShadowAuditor(primary,shadow,32,0.01)
        # Query intentionally depends on the primary residual, not audit noise.
        q = primary.reconstruct()[0]-keys[0]
        q /= np.linalg.norm(q)
        reading = auditor.reading(q)
        actual_primary = (primary.reconstruct()-keys)@q/math.sqrt(d)
        actual_shadow = (shadow.reconstruct()-keys)@q/math.sqrt(d)
        np.testing.assert_allclose(actual_primary,reading.contrast+actual_shadow,atol=1e-14)
        self.assertTrue(np.all(np.abs(actual_shadow)<=reading.audit_noise_radii+1e-12))
        self.assertTrue(np.all(np.abs(actual_primary)<=reading.primary_error_radii+1e-12))
        actual_tv = np.sum(np.abs(reading.probabilities-softmax(keys@q/math.sqrt(d))))/2
        self.assertLessEqual(actual_tv,reading.tv_upper+1e-12)

    def test_relaxation_against_all_discrete_corners(self):
        rng = np.random.default_rng(884)
        cases = 0
        for n in range(2,9):
            for _ in range(12):
                p = rng.uniform(0.001,1,n); p/=p.sum()
                c = rng.choice([0,0.1,0.4,math.log(2)],n)
                exact = 0.0
                for z in itertools.product([False,True],repeat=n):
                    z = np.asarray(z)
                    high = np.sum(p[z]*np.exp(c[z]))
                    low = np.sum(p[~z]*np.exp(-c[~z]))
                    exact = max(exact,high/(high+low)-p[z].sum())
                upper = relaxed_tv_bound(p,c,64)
                width = c.max()/64
                self.assertGreaterEqual(upper+1e-12,exact)
                self.assertLessEqual(upper,exact+p.max()+math.tanh(width/2)+1e-12)
                cases+=1
        self.assertEqual(cases,84)

    def test_empty_and_repeated_radius_cases(self):
        self.assertEqual(relaxed_tv_bound([0.3,0.7],[0,0]),0)
        for n in [2,10,128]:
            bound = relaxed_tv_bound(np.ones(n)/n,np.full(n,math.log(2)))
            self.assertAlmostEqual(bound,1/3,places=12)
        with self.assertRaises(ValueError):
            relaxed_tv_bound([0.5,0.5],[-1,1])

    def test_absorbing_fallback_really_stops_all_audits(self):
        keys = np.full((2,64),126.5)
        primary,shadow = quantize_keys(keys,4,30),quantize_keys(keys,8,31)
        auditor = IndependentShadowAuditor(primary,shadow,8,0.01)
        actual_calls = []
        original = auditor.reading
        def counted(q, **kwargs):
            actual_calls.append(1)
            return original(q, **kwargs)
        auditor.reading = counted
        def policy(history,t):
            return np.ones(64)/8
        result = run_absorbing_session(auditor,policy,np.array([1.0,0.0]),0,
                                      exact_keys=keys)
        self.assertEqual(result['status'],'absorbed_exact_mode')
        self.assertEqual(len(actual_calls),1)
        self.assertEqual(len(result['outputs']),8)
        for output in result['outputs']:
            self.assertAlmostEqual(float(output),0.5)
        self.assertTrue(all(row.get('audited') is False for row in result['telemetry'][1:]))

    def test_exact_fallback_rejects_wrong_original_cache(self):
        keys = np.ones((2,8))
        primary = quantize_keys(keys,4,40)
        shadow = quantize_keys(keys,8,41)
        auditor = IndependentShadowAuditor(primary,shadow,2,0.01)
        with self.assertRaises(ValueError):
            run_absorbing_session(auditor,lambda history,t: np.ones(8),
                                  np.array([1.0,0.0]),0,exact_keys=keys+1)

    def test_repair_history_budget(self):
        self.assertEqual(repair_history_count(10,0),1)
        self.assertEqual(repair_history_count(10,2),1+10+45)
        self.assertEqual(repair_history_count(10,2,3),1+30+405)


if __name__ == '__main__':
    unittest.main()
