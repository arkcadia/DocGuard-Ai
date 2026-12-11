"""Evaluation runner orchestrating dataset execution against an assistant."""

from __future__ import annotations

import statistics
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from docguard.connector.http_client import SafeAssistantClient
from docguard.evaluators.deterministic import evaluate_deterministic
from docguard.evaluators.faithfulness import evaluate_rag_diagnostics
from docguard.evaluators.metrics import compute_technical_metrics
from docguard.evaluators.semantic import evaluate_semantic
from docguard.llm.base import LLMProvider
from docguard.models.dataset import Dataset, TestCase
from docguard.models.report import CaseResult, RunReport, SemanticResult, TrialSummary


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, value))


class EvaluationRunner:
    """Runs an evaluation dataset against an assistant via SafeAssistantClient."""

    def __init__(
        self,
        client: SafeAssistantClient,
        llm: LLMProvider | None = None,
        *,
        use_semantic: bool = True,
        model: str | None = None,
        concurrency: int = 1,
        trials: int = 1,
    ) -> None:
        if use_semantic and llm is None:
            raise ValueError("llm must be provided when use_semantic=True")
        if model is not None and not model.strip():
            raise ValueError("model must not be empty or whitespace-only")
        if (
            isinstance(concurrency, bool)
            or not isinstance(concurrency, int)
            or not (1 <= concurrency <= 32)
        ):
            raise ValueError("concurrency must be an integer between 1 and 32")
        if isinstance(trials, bool) or not isinstance(trials, int) or not (1 <= trials <= 10):
            raise ValueError("trials must be an integer between 1 and 10")

        self.client = client
        self.llm = llm
        self.use_semantic = use_semantic
        self.model: str | None = model.strip() if model is not None else None
        self.concurrency = concurrency
        self.trials = trials

    def _run_single_trial(self, case: TestCase) -> CaseResult:
        resp = self.client.ask(case.question)
        det = evaluate_deterministic(case, resp)
        rag_diag = evaluate_rag_diagnostics(case, resp)

        sem: SemanticResult | None
        if self.use_semantic and self.llm is not None:
            sem = evaluate_semantic(case, resp, self.llm, model=self.model)
            case_passed = det.passed and sem.passed
            case_score = _clamp_unit((det.score + sem.score) / 2.0)
        else:
            sem = None
            case_passed = det.passed
            case_score = _clamp_unit(det.score)

        return CaseResult(
            case_id=case.id,
            question=case.question,
            source_doc=case.source_doc,
            source_revision=case.source_revision,
            answer=resp.answer,
            sources=list(resp.sources),
            http_status=resp.http_status,
            latency_ms=resp.latency_ms,
            error=resp.error,
            deterministic=det,
            semantic=sem,
            rag_diagnostics=rag_diag,
            passed=case_passed,
            score=case_score,
        )

    def _evaluate_case(self, case: TestCase) -> CaseResult:
        if self.trials == 1:
            return self._run_single_trial(case)

        trial_results = [self._run_single_trial(case) for _ in range(self.trials)]
        scores = [r.score for r in trial_results]
        passed_trials = sum(1 for r in trial_results if r.passed)
        failed_trials = self.trials - passed_trials
        score_mean = _clamp_unit(statistics.fmean(scores))
        score_std = statistics.pstdev(scores) if len(scores) > 1 else 0.0
        is_flaky = 0 < passed_trials < self.trials

        # Pick first failing trial as representative for debugging; otherwise last passing trial
        representative = next((r for r in trial_results if not r.passed), trial_results[-1])
        avg_latency = statistics.fmean(r.latency_ms for r in trial_results)

        summary = TrialSummary(
            trials=self.trials,
            passed_trials=passed_trials,
            failed_trials=failed_trials,
            scores=[round(s, 4) for s in scores],
            score_mean=round(score_mean, 4),
            score_std=round(score_std, 4),
            score_min=round(min(scores), 4),
            score_max=round(max(scores), 4),
            is_flaky=is_flaky,
        )
        return representative.model_copy(
            update={
                "passed": failed_trials == 0,
                "score": score_mean,
                "latency_ms": avg_latency,
                "trial_summary": summary,
            }
        )

    def run(self, dataset: Dataset) -> RunReport:
        """Execute all cases in `dataset` and aggregate results into a RunReport."""
        llm_model = (
            (self.model if self.model is not None else self.llm.model_name)
            if (self.use_semantic and self.llm is not None)
            else "none"
        )

        if self.concurrency == 1 or len(dataset.cases) <= 1:
            results = [self._evaluate_case(case) for case in dataset.cases]
        else:
            max_workers = min(self.concurrency, len(dataset.cases))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                results = list(pool.map(self._evaluate_case, dataset.cases))

        metrics = compute_technical_metrics(results)
        pass_rate = (
            _clamp_unit(metrics.passed_cases / metrics.total_cases)
            if metrics.total_cases > 0
            else 0.0
        )
        overall_score = (
            _clamp_unit(sum(r.score for r in results) / len(results)) if results else 0.0
        )

        return RunReport(
            run_id=f"run-{uuid.uuid4().hex[:12]}",
            timestamp=datetime.now(UTC),
            dataset_name=dataset.name,
            dataset_version=dataset.version,
            source_revision=dataset.source_revision,
            target_url=self.client.base_url,
            llm_model=llm_model,
            metrics=metrics,
            pass_rate=pass_rate,
            overall_score=overall_score,
            results=results,
        )


def run_evaluation(
    dataset: Dataset,
    client: SafeAssistantClient,
    llm: LLMProvider | None = None,
    *,
    use_semantic: bool = True,
    model: str | None = None,
    concurrency: int = 1,
    trials: int = 1,
) -> RunReport:
    """Convenience function executing a Dataset evaluation via EvaluationRunner."""
    runner = EvaluationRunner(
        client=client,
        llm=llm,
        use_semantic=use_semantic,
        model=model,
        concurrency=concurrency,
        trials=trials,
    )
    return runner.run(dataset)
