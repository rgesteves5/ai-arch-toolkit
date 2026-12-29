"""Pure admission policy; the store repeats the neutral limit check atomically."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from ai_arch_toolkit.core._metering._admission import (
    AdmissionDecision,
    MeterSnapshot,
    Reservation,
    limit_denial,
    unheld,
)
from ai_arch_toolkit.core._metering._operation import OperationRequest
from ai_arch_toolkit.core._metering._scope import Pricer
from ai_arch_toolkit.toolkit.budget._estimator import Estimator, HeuristicEstimator
from ai_arch_toolkit.toolkit.budget._exceptions import BudgetExceeded
from ai_arch_toolkit.toolkit.budget._policy import BudgetPolicy

__all__ = ["BudgetController"]


@dataclass(frozen=True, slots=True)
class BudgetController:
    """Admit operations under a budget; a strict budget reserves its estimator's worst case, which
    then also bounds the operation if it fails."""

    policy: BudgetPolicy
    estimator: Estimator = field(default_factory=HeuristicEstimator)

    def wants_request_size(self) -> bool:
        """Only strict admission needs the size; soft failures size lazily."""
        return self.policy.reserve == "strict"

    def priced_by(self, pricer: Pricer) -> BudgetController:
        """This budget in a run with its own ``pricer``: the default estimator holds at the prices
        the run settles at. An estimator given with prices of its own keeps them."""
        estimator = self.estimator
        # The class itself: a subclass has an estimate of its own.
        if type(estimator) is HeuristicEstimator and estimator.pricer is None:
            return replace(self, estimator=HeuristicEstimator(pricer=pricer))
        return self

    def admit(self, snapshot: MeterSnapshot, request: OperationRequest) -> AdmissionDecision:
        reservation = Reservation()
        if self.policy.reserve == "strict":
            estimate = self.estimator.estimate(request)
            if estimate is None:
                message = unheld(request, "a strict budget")
                return AdmissionDecision.deny(BudgetExceeded(message, dimension="cost"))
            if request.unlimited_output and self._caps_output():
                message = unheld(request, "a strict token cap")
                return AdmissionDecision.deny(BudgetExceeded(message, dimension="output_tokens"))
            reservation = estimate
        denial = self._exceeds(snapshot, request, reservation)
        if denial is not None:
            return AdmissionDecision.deny(denial)
        return AdmissionDecision.allow(reservation, self.policy.to_limits())

    def _caps_output(self) -> bool:
        policy = self.policy
        return policy.max_output_tokens is not None or policy.max_total_tokens is not None

    def _exceeds(
        self,
        snap: MeterSnapshot,
        request: OperationRequest,
        reservation: Reservation,
    ) -> BudgetExceeded | None:
        denial = limit_denial(snap, self.policy.to_limits(), request, reservation)
        if denial is not None:
            return BudgetExceeded(
                dimension=denial.dimension,
                limit=denial.limit,
                current=denial.current,
                attempted=denial.attempted,
            )
        if (
            self.policy.max_cost is not None
            and self.policy.unpriced == "fail_closed"
            and snap.unknown_cost_count > 0
        ):
            return BudgetExceeded(
                "a prior call could not be priced — failing closed under a cost cap",
                dimension="cost",
                limit=self.policy.max_cost,
            )
        return None
