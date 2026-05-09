#!/usr/bin/env python3
"""
Wrapper: comprehensive validation (cross-day stability, IC, distribution).
Merged into analysis_v2.factor_compute.validation.comprehensive_validation.run_comprehensive_validation
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_v2.factor_compute.validation.comprehensive_validation import run_comprehensive_validation

if __name__ == "__main__":
    result = run_comprehensive_validation()
    print(f"Grade: {result['grade']}  ({result['elapsed']:.0f}s)")
    print(f"Stability: {result['stability']['n_stable']}/{result['stability']['n_factors']} "
          f"({result['stability']['stable_pct']:.1%})")
    print(f"IC agreement: {result['ic']['n_sign_agreement']}/{result['ic']['n_factors']} "
          f"({result['ic']['agreement_pct']:.1%})")
    print(f"Distribution matched: {result['distribution']['n_matched']} factors")
