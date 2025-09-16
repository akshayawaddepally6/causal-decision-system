"""
Causal Inference Diagnostics and Validation

This module implements critical diagnostic checks for causal inference:
1. Overlap/Positivity: Do we have treated and control units across the covariate space?
2. Balance: Are covariates balanced after propensity weighting?
3. Sensitivity analysis: How robust are results to unmeasured confounding?
4. Model validation: Compare estimated vs. true effects (when ground truth available)

These checks are essential for defensible causal inference in production.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from scipy import stats


class CausalDiagnostics:
    """
    Comprehensive diagnostics for causal inference validity.
    
    Key Assumptions to Test:
    ------------------------
    1. OVERLAP (Positivity): 0 < P(T=1|X) < 1 for all X
       - Without overlap, we can't estimate treatment effects
       
    2. BALANCE: Covariates should be balanced between treated/control after adjustment
       - Standardized mean differences < 0.1 is good
       
    3. SENSITIVITY: How much unmeasured confounding would invalidate results?
    """
    
    def __init__(self):
        self.diagnostics_results = {}
        
    def check_overlap(
        self, 
        propensity_scores: np.ndarray,
        treatment: np.ndarray,
        threshold: float = 0.1
    ) -> Dict:
        """
        Check overlap/positivity assumption.
        
        Flags regions where P(T=1|X) is too close to 0 or 1.
        These are regions of poor overlap.
        
        Args:
            propensity_scores: Estimated P(T=1|X)
            treatment: Treatment indicator
            threshold: Flag if propensity < threshold or > (1-threshold)
            
        Returns:
            Dictionary with overlap diagnostics
        """
        # Identify extreme propensities
        too_low = propensity_scores < threshold
        too_high = propensity_scores > (1 - threshold)
        poor_overlap = too_low | too_high
        
        # Split by treatment group
        treated_idx = treatment == 1
        control_idx = treatment == 0
        
        results = {
            'pct_poor_overlap': poor_overlap.mean(),
            'pct_too_low': too_low.mean(),
            'pct_too_high': too_high.mean(),
            'min_propensity': propensity_scores.min(),
            'max_propensity': propensity_scores.max(),
            'treated_mean_propensity': propensity_scores[treated_idx].mean(),
            'control_mean_propensity': propensity_scores[control_idx].mean(),
            'propensity_scores': propensity_scores,
            'treatment': treatment
        }
        
        # Rule of thumb: < 5% poor overlap is acceptable
        results['overlap_ok'] = results['pct_poor_overlap'] < 0.05
        
        return results
    
    def check_balance(
        self,
        X: pd.DataFrame,
        treatment: np.ndarray,
        propensity_scores: np.ndarray
    ) -> pd.DataFrame:
        """
        Check covariate balance before and after propensity weighting.
        
        Uses Standardized Mean Difference (SMD):
        SMD = (mean_treated - mean_control) / pooled_std
        
        Rule of thumb:
        - |SMD| < 0.1: Good balance
        - |SMD| < 0.2: Acceptable
        - |SMD| >= 0.2: Concerning
        
        Args:
            X: Covariates
            treatment: Treatment indicator
            propensity_scores: For weighting
            
        Returns:
            DataFrame with balance statistics
        """
        balance_stats = []
        
        treated_idx = treatment == 1
        control_idx = treatment == 0
        
        # Inverse propensity weights
        weights_treated = 1 / propensity_scores[treated_idx]
        weights_control = 1 / (1 - propensity_scores[control_idx])
        
        for col in X.columns:
            # Unweighted statistics
            mean_t = X.loc[treated_idx, col].mean()
            mean_c = X.loc[control_idx, col].mean()
            std_t = X.loc[treated_idx, col].std()
            std_c = X.loc[control_idx, col].std()
            pooled_std = np.sqrt((std_t**2 + std_c**2) / 2)
            smd_unweighted = (mean_t - mean_c) / pooled_std if pooled_std > 0 else 0
            
            # Weighted statistics
            mean_t_w = np.average(X.loc[treated_idx, col], weights=weights_treated)
            mean_c_w = np.average(X.loc[control_idx, col], weights=weights_control)
            
            # Weighted standard deviations
            var_t_w = np.average((X.loc[treated_idx, col] - mean_t_w)**2, weights=weights_treated)
            var_c_w = np.average((X.loc[control_idx, col] - mean_c_w)**2, weights=weights_control)
            pooled_std_w = np.sqrt((var_t_w + var_c_w) / 2)
            smd_weighted = (mean_t_w - mean_c_w) / pooled_std_w if pooled_std_w > 0 else 0
            
            balance_stats.append({
                'variable': col,
                'smd_unweighted': smd_unweighted,
                'smd_weighted': smd_weighted,
                'mean_treated': mean_t,
                'mean_control': mean_c,
                'improvement': abs(smd_unweighted) - abs(smd_weighted)
            })
        
        balance_df = pd.DataFrame(balance_stats)
        balance_df['balanced'] = balance_df['smd_weighted'].abs() < 0.1
        
        return balance_df
    
    def validate_against_truth(
        self,
        estimated_cate: np.ndarray,
        true_cate: np.ndarray,
        estimated_ate: float,
        feature_names: List[str],
        X: pd.DataFrame
    ) -> Dict:
        """
        Validate estimated effects against ground truth (when available).
        
        This is only possible with synthetic data but is crucial for
        demonstrating that our methods work.
        
        Args:
            estimated_cate: Our CATE estimates
            true_cate: True CATE from DGP
            estimated_ate: Our ATE estimate
            feature_names: Names of features
            X: Feature matrix
            
        Returns:
            Validation metrics
        """
        # Overall correlation
        correlation = np.corrcoef(estimated_cate, true_cate)[0, 1]
        
        # RMSE
        rmse = np.sqrt(np.mean((estimated_cate - true_cate)**2))
        
        # MAE
        mae = np.mean(np.abs(estimated_cate - true_cate))
        
        # R-squared
        ss_res = np.sum((true_cate - estimated_cate)**2)
        ss_tot = np.sum((true_cate - true_cate.mean())**2)
        r_squared = 1 - (ss_res / ss_tot)
        
        # ATE error
        true_ate = true_cate.mean()
        ate_error = abs(estimated_ate - true_ate)
        ate_pct_error = ate_error / true_ate if true_ate != 0 else float('inf')
        
        # Rank correlation (do we rank treatment priority correctly?)
        rank_corr = stats.spearmanr(estimated_cate, true_cate)[0]
        
        # Decile analysis: How well do we identify high vs low responders?
        estimated_deciles = pd.qcut(estimated_cate, q=10, labels=False, duplicates='drop')
        true_cate_by_decile = pd.DataFrame({
            'decile': estimated_deciles,
            'true_cate': true_cate
        }).groupby('decile')['true_cate'].mean()
        
        results = {
            'correlation': correlation,
            'rank_correlation': rank_corr,
            'rmse': rmse,
            'mae': mae,
            'r_squared': r_squared,
            'true_ate': true_ate,
            'estimated_ate': estimated_ate,
            'ate_error': ate_error,
            'ate_pct_error': ate_pct_error,
            'true_cate_by_estimated_decile': true_cate_by_decile
        }
        
        return results
    
    def sensitivity_analysis_simple(
        self,
        ate: float,
        n_treated: int,
        n_control: int
    ) -> Dict:
        """
        Simple sensitivity analysis for unmeasured confounding.
        
        Asks: How strong would unmeasured confounding need to be
        to explain away the observed effect?
        
        Uses the E-value approach (VanderWeele & Ding, 2017):
        E-value = the minimum strength of association (on RR scale) that
        unmeasured confounder would need to have with both treatment and
        outcome to explain away the observed effect.
        
        This is a simplified version - for production, use sensitivity
        packages like sensemakr.
        """
        # Convert to risk ratio scale (approximate)
        # For small effects, RR ≈ 1 + effect
        rr = 1 + ate
        
        # E-value formula (simplified)
        e_value = rr + np.sqrt(rr * (rr - 1))
        
        results = {
            'e_value': e_value,
            'interpretation': self._interpret_e_value(e_value)
        }
        
        return results
    
    def _interpret_e_value(self, e_value: float) -> str:
        """Interpret E-value magnitude"""
        if e_value < 1.5:
            return "WEAK: Small unmeasured confounding could explain effect"
        elif e_value < 2.5:
            return "MODERATE: Moderate unmeasured confounding needed"
        elif e_value < 4:
            return "STRONG: Strong unmeasured confounding needed"
        else:
            return "VERY STRONG: Very strong unmeasured confounding needed"
    
    def run_all_diagnostics(
        self,
        X: pd.DataFrame,
        treatment: np.ndarray,
        propensity_scores: np.ndarray,
        estimated_cate: np.ndarray,
        estimated_ate: float,
        true_cate: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Run complete diagnostic suite.
        
        Returns:
            Dictionary with all diagnostic results
        """
        print("Running diagnostic checks...")
        
        # 1. Overlap check
        print("  - Checking overlap...")
        overlap_results = self.check_overlap(propensity_scores, treatment)
        
        # 2. Balance check
        print("  - Checking covariate balance...")
        balance_results = self.check_balance(X, treatment, propensity_scores)
        
        # 3. Sensitivity analysis
        print("  - Running sensitivity analysis...")
        n_treated = treatment.sum()
        n_control = len(treatment) - n_treated
        sensitivity_results = self.sensitivity_analysis_simple(
            estimated_ate, n_treated, n_control
        )
        
        # 4. Validation against truth (if available)
        validation_results = None
        if true_cate is not None:
            print("  - Validating against ground truth...")
            validation_results = self.validate_against_truth(
                estimated_cate, true_cate, estimated_ate,
                X.columns.tolist(), X
            )
        
        all_results = {
            'overlap': overlap_results,
            'balance': balance_results,
            'sensitivity': sensitivity_results,
            'validation': validation_results
        }
        
        print("✓ Diagnostics complete")
        
        return all_results
    
    def generate_diagnostic_report(self, diagnostics: Dict) -> str:
        """
        Generate human-readable diagnostic report.
        
        Returns:
            Formatted report string
        """
        report = []
        report.append("=" * 80)
        report.append("CAUSAL INFERENCE DIAGNOSTIC REPORT")
        report.append("=" * 80)
        
        # Overlap
        report.append("\n1. OVERLAP / POSITIVITY CHECK")
        report.append("-" * 80)
        overlap = diagnostics['overlap']
        report.append(f"Poor overlap region: {overlap['pct_poor_overlap']:.1%}")
        report.append(f"Propensity range: [{overlap['min_propensity']:.3f}, {overlap['max_propensity']:.3f}]")
        status = "✓ PASS" if overlap['overlap_ok'] else "✗ FAIL"
        report.append(f"Status: {status}")
        
        # Balance
        report.append("\n2. COVARIATE BALANCE CHECK")
        report.append("-" * 80)
        balance = diagnostics['balance']
        n_balanced = balance['balanced'].sum()
        n_total = len(balance)
        report.append(f"Variables balanced: {n_balanced}/{n_total}")
        report.append(f"\nWorst balanced variables (after weighting):")
        worst_3 = balance.nlargest(3, 'smd_weighted')
        for _, row in worst_3.iterrows():
            report.append(f"  {row['variable']}: SMD = {row['smd_weighted']:.3f}")
        
        # Sensitivity
        report.append("\n3. SENSITIVITY TO UNMEASURED CONFOUNDING")
        report.append("-" * 80)
        sens = diagnostics['sensitivity']
        report.append(f"E-value: {sens['e_value']:.2f}")
        report.append(f"Interpretation: {sens['interpretation']}")
        
        # Validation (if available)
        if diagnostics['validation'] is not None:
            report.append("\n4. VALIDATION AGAINST GROUND TRUTH")
            report.append("-" * 80)
            val = diagnostics['validation']
            report.append(f"CATE correlation: {val['correlation']:.3f}")
            report.append(f"CATE RMSE: {val['rmse']:.4f}")
            report.append(f"ATE error: {val['ate_error']:.4f} ({val['ate_pct_error']:.1%})")
            report.append(f"Rank correlation: {val['rank_correlation']:.3f}")
        
        report.append("\n" + "=" * 80)
        
        return "\n".join(report)


if __name__ == "__main__":
    # Quick test
    from data.data_generator import generate_data
    from models.causal_inference import CausalInferencePipeline
    
    print("Generating test data...")
    train_df, test_df = generate_data(n_samples=10000)
    
    feature_cols = [
        'engagement_score', 'tenure_months', 'usage_last_30d',
        'support_tickets', 'payment_failures', 'churn_risk_score'
    ]
    
    print("Fitting models...")
    pipeline = CausalInferencePipeline()
    pipeline.fit(train_df, feature_cols)
    results = pipeline.estimate_effects(test_df)
    
    print("\nRunning diagnostics...")
    diagnostics = CausalDiagnostics()
    diag_results = diagnostics.run_all_diagnostics(
        X=test_df[feature_cols],
        treatment=test_df['treatment'].values,
        propensity_scores=results['propensity_scores'],
        estimated_cate=results['cate_predictions'],
        estimated_ate=results['ate']['ate'],
        true_cate=test_df['true_cate'].values
    )
    
    print("\n" + diagnostics.generate_diagnostic_report(diag_results))
