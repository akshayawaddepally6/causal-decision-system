"""
Decision Optimization Layer

This is the CRITICAL component that distinguishes a causal inference project
from a prediction project. We convert causal estimates (CATE) into optimal
treatment decisions under business constraints.

Key Components:
1. Business objective function (expected profit)
2. Treatment policy optimization under constraints
3. Policy evaluation and comparison
4. Interpretable decision rules
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
import warnings


@dataclass
class BusinessConfig:
    """
    Business parameters for decision optimization.
    
    These should come from Finance/Product teams in production.
    """
    # Revenue
    revenue_per_retained_user: float = 50.0  # Monthly subscription value
    
    # Costs
    discount_cost: float = 10.0  # Cost of 20% discount
    treatment_delivery_cost: float = 0.50  # Email/notification cost
    
    # Constraints
    max_treatment_rate: float = 0.30  # Can only treat 30% of users (budget)
    min_treatment_rate: float = 0.05  # Must treat at least 5% (business req)
    
    # Risk tolerance
    confidence_level: float = 0.80  # Use conservative CATE estimates
    
    def total_treatment_cost(self) -> float:
        """Total cost per treatment"""
        return self.discount_cost + self.treatment_delivery_cost


class TreatmentPolicy:
    """
    Represents a treatment assignment policy.
    
    A policy is a function: user features -> {treat, don't treat}
    
    We consider several policy types:
    1. Random: Treat X% randomly (baseline)
    2. Threshold: Treat if CATE > threshold
    3. Top-K: Treat top K% by CATE
    4. Optimized: Maximize expected value under constraints
    """
    
    def __init__(self, name: str, config: BusinessConfig):
        self.name = name
        self.config = config
        
    def assign_treatment(
        self,
        cate_estimates: np.ndarray,
        cate_std: Optional[np.ndarray] = None,
        user_features: Optional[pd.DataFrame] = None
    ) -> np.ndarray:
        """
        Assign treatment to users.
        
        Returns:
            Binary array: 1 = treat, 0 = don't treat
        """
        raise NotImplementedError


class RandomPolicy(TreatmentPolicy):
    """Baseline: Random treatment assignment"""
    
    def __init__(self, config: BusinessConfig, treatment_rate: float = 0.3):
        super().__init__(f"Random ({treatment_rate:.0%})", config)
        self.treatment_rate = treatment_rate
        
    def assign_treatment(
        self,
        cate_estimates: np.ndarray,
        cate_std: Optional[np.ndarray] = None,
        user_features: Optional[pd.DataFrame] = None
    ) -> np.ndarray:
        n = len(cate_estimates)
        return np.random.binomial(1, self.treatment_rate, n)


class TopKPolicy(TreatmentPolicy):
    """Treat top K% by predicted CATE"""
    
    def __init__(self, config: BusinessConfig, k: float = 0.3):
        super().__init__(f"Top-K (k={k:.0%})", config)
        self.k = k
        
    def assign_treatment(
        self,
        cate_estimates: np.ndarray,
        cate_std: Optional[np.ndarray] = None,
        user_features: Optional[pd.DataFrame] = None
    ) -> np.ndarray:
        n = len(cate_estimates)
        n_treat = int(n * self.k)
        
        # Treat top-k by CATE
        treatment = np.zeros(n)
        top_k_idx = np.argsort(cate_estimates)[-n_treat:]
        treatment[top_k_idx] = 1
        
        return treatment


class ConservativeTopKPolicy(TreatmentPolicy):
    """
    Treat top K% by CONSERVATIVE CATE estimate.
    
    Conservative estimate = CATE - (z_score * std_error)
    
    This accounts for uncertainty in treatment effect estimates.
    More defensible in production.
    """
    
    def __init__(self, config: BusinessConfig, k: float = 0.3):
        super().__init__(f"Conservative Top-K (k={k:.0%})", config)
        self.k = k
        
    def assign_treatment(
        self,
        cate_estimates: np.ndarray,
        cate_std: Optional[np.ndarray] = None,
        user_features: Optional[pd.DataFrame] = None
    ) -> np.ndarray:
        n = len(cate_estimates)
        n_treat = int(n * self.k)
        
        # Conservative estimate (lower bound of confidence interval)
        if cate_std is not None:
            # Use 80% confidence (1.28 z-score)
            conservative_cate = cate_estimates - 1.28 * cate_std
        else:
            conservative_cate = cate_estimates
        
        # Treat top-k by conservative CATE
        treatment = np.zeros(n)
        top_k_idx = np.argsort(conservative_cate)[-n_treat:]
        treatment[top_k_idx] = 1
        
        return treatment


class ExpectedValuePolicy(TreatmentPolicy):
    """
    Optimal policy: Treat if expected incremental value > 0.
    
    Expected value = (CATE * revenue) - treatment_cost
    
    With uncertainty:
    Conservative expected value = (conservative_CATE * revenue) - treatment_cost
    """
    
    def __init__(self, config: BusinessConfig, use_conservative: bool = True):
        name = "Expected Value (Conservative)" if use_conservative else "Expected Value"
        super().__init__(name, config)
        self.use_conservative = use_conservative
        
    def assign_treatment(
        self,
        cate_estimates: np.ndarray,
        cate_std: Optional[np.ndarray] = None,
        user_features: Optional[pd.DataFrame] = None
    ) -> np.ndarray:
        # Conservative CATE estimate
        if self.use_conservative and cate_std is not None:
            cate_for_decision = cate_estimates - 1.28 * cate_std
        else:
            cate_for_decision = cate_estimates
        
        # Expected incremental value
        expected_incremental_revenue = cate_for_decision * self.config.revenue_per_retained_user
        expected_value = expected_incremental_revenue - self.config.total_treatment_cost()
        
        # Treat if positive expected value
        treatment = (expected_value > 0).astype(int)
        
        # Enforce max treatment rate constraint
        if treatment.mean() > self.config.max_treatment_rate:
            # Treat only top max_treatment_rate by expected value
            n = len(treatment)
            n_treat = int(n * self.config.max_treatment_rate)
            treatment = np.zeros(n)
            top_idx = np.argsort(expected_value)[-n_treat:]
            treatment[top_idx] = 1
        
        return treatment


class DecisionOptimizer:
    """
    Orchestrates the decision optimization process.
    
    Steps:
    1. Take CATE estimates from causal model
    2. Apply multiple candidate policies
    3. Evaluate each policy's expected business value
    4. Select optimal policy
    5. Generate interpretable decision table
    """
    
    def __init__(self, config: BusinessConfig):
        self.config = config
        self.policies = self._create_policies()
        
    def _create_policies(self) -> List[TreatmentPolicy]:
        """Create candidate policies to evaluate"""
        policies = [
            RandomPolicy(self.config, treatment_rate=0.2),
            RandomPolicy(self.config, treatment_rate=0.3),
            TopKPolicy(self.config, k=0.2),
            TopKPolicy(self.config, k=0.3),
            ConservativeTopKPolicy(self.config, k=0.3),
            ExpectedValuePolicy(self.config, use_conservative=True),
            ExpectedValuePolicy(self.config, use_conservative=False),
        ]
        return policies
    
    def evaluate_policy(
        self,
        policy: TreatmentPolicy,
        cate_estimates: np.ndarray,
        cate_std: np.ndarray,
        true_cate: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Evaluate a policy's expected performance.
        
        If true_cate available (synthetic data), compute TRUE expected value.
        Otherwise, use estimated CATE.
        """
        # Assign treatment according to policy
        treatment = policy.assign_treatment(cate_estimates, cate_std)
        
        # Use true CATE if available, otherwise estimated
        cate_for_eval = true_cate if true_cate is not None else cate_estimates
        
        # Compute expected outcomes
        n_treated = treatment.sum()
        treatment_rate = treatment.mean()
        
        # Expected incremental retention from treatment
        expected_incremental_retention = (treatment * cate_for_eval).sum()
        
        # Expected revenue
        expected_incremental_revenue = (
            expected_incremental_retention * self.config.revenue_per_retained_user
        )
        
        # Total costs
        total_treatment_cost = n_treated * self.config.total_treatment_cost()
        
        # Net value
        expected_net_value = expected_incremental_revenue - total_treatment_cost
        
        # Per-user metrics
        expected_value_per_user = expected_net_value / len(cate_estimates)
        
        # Average CATE among treated
        avg_cate_treated = cate_for_eval[treatment == 1].mean() if n_treated > 0 else 0
        
        results = {
            'policy_name': policy.name,
            'treatment_rate': treatment_rate,
            'n_treated': int(n_treated),
            'expected_incremental_retention': expected_incremental_retention,
            'expected_incremental_revenue': expected_incremental_revenue,
            'total_treatment_cost': total_treatment_cost,
            'expected_net_value': expected_net_value,
            'expected_value_per_user': expected_value_per_user,
            'avg_cate_treated': avg_cate_treated,
            'treatment_assignments': treatment
        }
        
        return results
    
    def optimize(
        self,
        cate_estimates: np.ndarray,
        cate_std: np.ndarray,
        true_cate: Optional[np.ndarray] = None
    ) -> Tuple[TreatmentPolicy, pd.DataFrame]:
        """
        Evaluate all policies and select the best one.
        
        Returns:
            (best_policy, policy_comparison_table)
        """
        print("Evaluating treatment policies...")
        
        policy_results = []
        
        for policy in self.policies:
            results = self.evaluate_policy(
                policy, cate_estimates, cate_std, true_cate
            )
            policy_results.append(results)
        
        # Create comparison table
        comparison_df = pd.DataFrame([
            {
                'Policy': r['policy_name'],
                'Treatment Rate': f"{r['treatment_rate']:.1%}",
                'Expected Net Value': f"${r['expected_net_value']:,.0f}",
                'Value per User': f"${r['expected_value_per_user']:.2f}",
                'Avg CATE (Treated)': f"{r['avg_cate_treated']:.3f}"
            }
            for r in policy_results
        ])
        
        # Select best policy by expected net value
        best_idx = np.argmax([r['expected_net_value'] for r in policy_results])
        best_policy = self.policies[best_idx]
        
        print(f"✓ Best policy: {best_policy.name}")
        
        return best_policy, comparison_df, policy_results
    
    def generate_decision_table(
        self,
        user_df: pd.DataFrame,
        cate_estimates: np.ndarray,
        cate_std: np.ndarray,
        policy: TreatmentPolicy
    ) -> pd.DataFrame:
        """
        Generate final decision table for deployment.
        
        This is the deliverable: a table telling business which users to treat.
        
        Columns:
        - user_id
        - treat (0/1)
        - estimated_cate
        - cate_uncertainty
        - expected_value
        - treatment_priority (rank)
        """
        # Get treatment assignments
        treatment = policy.assign_treatment(cate_estimates, cate_std)
        
        # Conservative CATE
        conservative_cate = cate_estimates - 1.28 * cate_std
        
        # Expected value per user
        expected_incremental_revenue = conservative_cate * self.config.revenue_per_retained_user
        expected_value = expected_incremental_revenue - self.config.total_treatment_cost()
        
        # Priority ranking (1 = highest priority)
        priority_score = conservative_cate
        priority_rank = len(cate_estimates) - np.argsort(np.argsort(priority_score))
        
        # Build decision table
        decision_table = pd.DataFrame({
            'user_id': user_df['user_id'].values if 'user_id' in user_df.columns else range(len(user_df)),
            'treat': treatment,
            'estimated_cate': cate_estimates,
            'cate_std': cate_std,
            'conservative_cate': conservative_cate,
            'expected_value': expected_value,
            'treatment_priority': priority_rank
        })
        
        # Add key user features for interpretability
        feature_cols = ['engagement_score', 'tenure_months', 'churn_risk_score']
        for col in feature_cols:
            if col in user_df.columns:
                decision_table[col] = user_df[col].values
        
        # Sort by priority
        decision_table = decision_table.sort_values('treatment_priority')
        
        return decision_table


def create_policy_summary(
    decision_table: pd.DataFrame,
    config: BusinessConfig
) -> str:
    """
    Create executive summary of the treatment policy.
    
    This is what you'd present to leadership.
    """
    n_total = len(decision_table)
    n_treat = decision_table['treat'].sum()
    treatment_rate = n_treat / n_total
    
    total_cost = n_treat * config.total_treatment_cost()
    expected_value = decision_table[decision_table['treat'] == 1]['expected_value'].sum()
    
    avg_cate_treated = decision_table[decision_table['treat'] == 1]['estimated_cate'].mean()
    avg_cate_not_treated = decision_table[decision_table['treat'] == 0]['estimated_cate'].mean()
    
    summary = f"""
TREATMENT POLICY SUMMARY
{'=' * 80}

POPULATION
- Total users: {n_total:,}
- Users to treat: {n_treat:,} ({treatment_rate:.1%})
- Users not treated: {n_total - n_treat:,} ({1-treatment_rate:.1%})

EXPECTED BUSINESS IMPACT
- Total treatment cost: ${total_cost:,.0f}
- Expected net value: ${expected_value:,.0f}
- ROI: {(expected_value / total_cost - 1) * 100:.1f}%

TARGETING EFFECTIVENESS
- Avg CATE (treated): {avg_cate_treated:.3f} ({avg_cate_treated*100:.1f}pp lift)
- Avg CATE (not treated): {avg_cate_not_treated:.3f} ({avg_cate_not_treated*100:.1f}pp lift)
- Targeting ratio: {avg_cate_treated / avg_cate_not_treated:.2f}x

DECISION RULE
- Treat if: Conservative CATE estimate suggests positive expected value
- Conservative estimate uses 80% confidence lower bound
- Subject to budget constraint: max {config.max_treatment_rate:.0%} treatment rate

DEPLOYMENT
- Decision table contains {n_treat:,} users to receive discount offer
- Priority ranking provided for phased rollout if needed
"""
    
    return summary


if __name__ == "__main__":
    # Test the decision optimizer
    from data.data_generator import generate_data
    from models.causal_inference import CausalInferencePipeline
    
    print("Generating data...")
    train_df, test_df = generate_data(n_samples=10000)
    
    feature_cols = [
        'engagement_score', 'tenure_months', 'usage_last_30d',
        'support_tickets', 'payment_failures', 'churn_risk_score'
    ]
    
    print("Fitting causal models...")
    pipeline = CausalInferencePipeline()
    pipeline.fit(train_df, feature_cols)
    
    print("Estimating CATE...")
    cate, cate_std = pipeline.predict_cate(test_df[feature_cols])
    
    print("\nOptimizing treatment policy...")
    config = BusinessConfig()
    optimizer = DecisionOptimizer(config)
    
    best_policy, comparison_df, _ = optimizer.optimize(
        cate, cate_std, test_df['true_cate'].values
    )
    
    print("\n" + "=" * 80)
    print("POLICY COMPARISON")
    print("=" * 80)
    print(comparison_df.to_string(index=False))
    
    print("\n\nGenerating decision table...")
    decision_table = optimizer.generate_decision_table(
        test_df, cate, cate_std, best_policy
    )
    
    print(create_policy_summary(decision_table, config))
