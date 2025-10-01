"""
Batch Deployment Script

This script runs the complete causal inference pipeline and generates
a decision table for deployment. This is the production deployment mode
for this system - it runs offline on a schedule (weekly/monthly) and
outputs treatment decisions.

Usage:
    python batch_deploy.py --output decision_table.csv
"""

import argparse
import sys
import os
from datetime import datetime
import pandas as pd

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data_generator import generate_data
from models.causal_inference import CausalInferencePipeline
from models.decision_optimizer import DecisionOptimizer, BusinessConfig, create_policy_summary
from evaluation.diagnostics import CausalDiagnostics


def print_section(title):
    """Print formatted section header"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def run_pipeline(output_path: str, n_samples: int = 50000):
    """
    Run complete causal inference and decision optimization pipeline.
    
    Steps:
    1. Generate/load data
    2. Fit causal models
    3. Estimate treatment effects
    4. Run diagnostics
    5. Optimize treatment policy
    6. Generate decision table
    7. Export results
    """
    
    print_section("CAUSAL DECISION SYSTEM - BATCH DEPLOYMENT")
    print(f"Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Output: {output_path}")
    
    # ============================================
    # STEP 1: DATA LOADING
    # ============================================
    print_section("STEP 1: DATA LOADING")
    
    print("Generating synthetic data...")
    train_df, test_df = generate_data(n_samples=n_samples, random_seed=42)
    
    print(f"✓ Train set: {len(train_df):,} users")
    print(f"✓ Test set: {len(test_df):,} users")
    print(f"✓ Treatment rate: {train_df['treatment'].mean():.1%}")
    print(f"✓ Base retention: {train_df['retention'].mean():.1%}")
    
    # ============================================
    # STEP 2: CAUSAL MODEL TRAINING
    # ============================================
    print_section("STEP 2: CAUSAL MODEL TRAINING")
    
    feature_cols = [
        'engagement_score',
        'tenure_months',
        'usage_last_30d',
        'support_tickets',
        'payment_failures',
        'churn_risk_score'
    ]
    
    print("Fitting causal inference models...")
    print("  - Doubly Robust estimator")
    print("  - Causal Forest (this may take a few minutes)...")
    
    pipeline = CausalInferencePipeline()
    pipeline.fit(train_df, feature_cols)
    
    print("✓ Models fitted successfully")
    
    # ============================================
    # STEP 3: TREATMENT EFFECT ESTIMATION
    # ============================================
    print_section("STEP 3: TREATMENT EFFECT ESTIMATION")
    
    print("Estimating treatment effects on test set...")
    results = pipeline.estimate_effects(test_df)
    
    ate = results['ate']
    true_ate = test_df['true_cate'].mean()
    
    print(f"\n📊 AVERAGE TREATMENT EFFECT (ATE)")
    print(f"  Estimated ATE: {ate['ate']:.4f}")
    print(f"  95% CI: [{ate['ci_lower']:.4f}, {ate['ci_upper']:.4f}]")
    print(f"  True ATE: {true_ate:.4f}")
    print(f"  Estimation error: {abs(ate['ate'] - true_ate):.4f}")
    
    coverage = ate['ci_lower'] <= true_ate <= ate['ci_upper']
    print(f"  CI coverage: {'✓ YES' if coverage else '✗ NO'}")
    
    print(f"\n📊 HETEROGENEOUS TREATMENT EFFECTS (CATE)")
    print(f"  CATE mean: {results['cate_mean']:.4f}")
    print(f"  CATE std: {results['cate_std']:.4f}")
    print(f"  CATE range: [{results['cate_min']:.4f}, {results['cate_max']:.4f}]")
    print(f"  Heterogeneity span: {results['cate_max'] - results['cate_min']:.4f}")
    
    # ============================================
    # STEP 4: DIAGNOSTIC CHECKS
    # ============================================
    print_section("STEP 4: DIAGNOSTIC CHECKS")
    
    print("Running causal inference diagnostics...")
    diagnostics = CausalDiagnostics()
    
    diag_results = diagnostics.run_all_diagnostics(
        X=test_df[feature_cols],
        treatment=test_df['treatment'].values,
        propensity_scores=results['propensity_scores'],
        estimated_cate=results['cate_predictions'],
        estimated_ate=ate['ate'],
        true_cate=test_df['true_cate'].values
    )
    
    print("\n" + diagnostics.generate_diagnostic_report(diag_results))
    
    # Flag any issues
    issues = []
    if not diag_results['overlap']['overlap_ok']:
        issues.append("⚠️  Overlap assumption may be violated")
    
    if (diag_results['balance']['balanced'].sum() / len(diag_results['balance'])) < 0.8:
        issues.append("⚠️  Poor covariate balance detected")
    
    if issues:
        print("\n⚠️  WARNINGS:")
        for issue in issues:
            print(f"  {issue}")
        print("\nReview diagnostic report above before deploying decisions.")
    else:
        print("\n✓ All diagnostic checks passed")
    
    # ============================================
    # STEP 5: POLICY OPTIMIZATION
    # ============================================
    print_section("STEP 5: POLICY OPTIMIZATION")
    
    config = BusinessConfig(
        revenue_per_retained_user=50.0,
        discount_cost=10.0,
        max_treatment_rate=0.30
    )
    
    print("Business configuration:")
    print(f"  Revenue per retained user: ${config.revenue_per_retained_user}")
    print(f"  Discount cost: ${config.discount_cost}")
    print(f"  Max treatment rate: {config.max_treatment_rate:.0%}")
    
    print("\nEvaluating treatment policies...")
    optimizer = DecisionOptimizer(config)
    
    best_policy, comparison_df, policy_results = optimizer.optimize(
        cate_estimates=results['cate_predictions'],
        cate_std=results['cate_uncertainty'],
        true_cate=test_df['true_cate'].values
    )
    
    print("\n📊 POLICY COMPARISON")
    print(comparison_df.to_string(index=False))
    
    print(f"\n🏆 RECOMMENDED POLICY: {best_policy.name}")
    
    # Get best policy results
    best_results = [r for r in policy_results if r['policy_name'] == best_policy.name][0]
    print(f"\n💰 Expected Business Impact:")
    print(f"  Treatment rate: {best_results['treatment_rate']:.1%}")
    print(f"  Users to treat: {best_results['n_treated']:,}")
    print(f"  Expected net value: ${best_results['expected_net_value']:,.0f}")
    print(f"  Value per user: ${best_results['expected_value_per_user']:.2f}")
    print(f"  ROI: {(best_results['expected_incremental_revenue'] / best_results['total_treatment_cost'] - 1) * 100:.1f}%")
    
    # ============================================
    # STEP 6: GENERATE DECISION TABLE
    # ============================================
    print_section("STEP 6: GENERATE DECISION TABLE")
    
    print("Creating treatment decision table...")
    decision_table = optimizer.generate_decision_table(
        user_df=test_df,
        cate_estimates=results['cate_predictions'],
        cate_std=results['cate_uncertainty'],
        policy=best_policy
    )
    
    print(create_policy_summary(decision_table, config))
    
    # ============================================
    # STEP 7: EXPORT RESULTS
    # ============================================
    print_section("STEP 7: EXPORT RESULTS")
    
    print(f"Exporting decision table to: {output_path}")
    decision_table.to_csv(output_path, index=False)
    print("✓ Decision table exported")
    
    # Export summary report
    report_path = output_path.replace('.csv', '_report.txt')
    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("CAUSAL DECISION SYSTEM - DEPLOYMENT REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("CAUSAL INFERENCE RESULTS\n")
        f.write("-" * 80 + "\n")
        f.write(f"ATE: {ate['ate']:.4f} [{ate['ci_lower']:.4f}, {ate['ci_upper']:.4f}]\n")
        f.write(f"CATE range: [{results['cate_min']:.4f}, {results['cate_max']:.4f}]\n\n")
        
        f.write("DIAGNOSTICS\n")
        f.write("-" * 80 + "\n")
        f.write(diagnostics.generate_diagnostic_report(diag_results))
        f.write("\n\n")
        
        f.write("POLICY RECOMMENDATION\n")
        f.write("-" * 80 + "\n")
        f.write(f"Policy: {best_policy.name}\n")
        f.write(f"Expected net value: ${best_results['expected_net_value']:,.0f}\n")
        f.write(f"Treatment rate: {best_results['treatment_rate']:.1%}\n\n")
        
        f.write("POLICY COMPARISON\n")
        f.write("-" * 80 + "\n")
        f.write(comparison_df.to_string(index=False))
        f.write("\n\n")
        
        f.write(create_policy_summary(decision_table, config))
    
    print(f"✓ Summary report exported to: {report_path}")
    
    # Sample of decision table
    print("\n📋 SAMPLE OF DECISION TABLE (first 10 users to treat):")
    sample = decision_table[decision_table['treat'] == 1].head(10)
    print(sample[['user_id', 'treat', 'estimated_cate', 'expected_value', 'treatment_priority']].to_string(index=False))
    
    print_section("DEPLOYMENT COMPLETE")
    print(f"✓ Decision table: {output_path}")
    print(f"✓ Summary report: {report_path}")
    print(f"✓ Ready for deployment to CRM/marketing systems")
    
    return decision_table, results, diag_results


def main():
    parser = argparse.ArgumentParser(
        description="Run causal inference pipeline and generate treatment decisions"
    )
    parser.add_argument(
        '--output',
        type=str,
        default='decision_table.csv',
        help='Output path for decision table (default: decision_table.csv)'
    )
    parser.add_argument(
        '--n-samples',
        type=int,
        default=50000,
        help='Number of samples to generate (default: 50000)'
    )
    
    args = parser.parse_args()
    
    run_pipeline(args.output, args.n_samples)


if __name__ == "__main__":
    main()
