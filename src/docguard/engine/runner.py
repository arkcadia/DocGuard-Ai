"""Evaluation runner orchestrating dataset execution against an assistant."""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from docguard.connector.http_client import SafeAssistantClient
from docguard.evaluators.deterministic import evaluate_deterministic
from docguard.evaluators.metrics import compute_technical_metrics
from docguard.evaluators.semantic import evaluate_semantic
from docguard.llm.base import LLMProvider
from docguard.models.dataset import Dataset, TestCase
from docguard.models.report import CaseResult, RunReport, SemanticResult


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

        self.client = client
        self.llm = llm
        self.use_semantic = use_semantic
        self.model: str | None = model.strip() if model is not None else None
        self.concurrency = concurrency

    def _evaluate_case(self, case: TestCase) -> CaseResult:
        resp = self.client.ask(case.question)
        det = evaluate_deterministic(case, resp)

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
            passed=case_passed,
            score=case_score,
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
) -> RunReport:
    """Convenience function executing a Dataset evaluation via EvaluationRunner."""
    runner = EvaluationRunner(
        client=client,
        llm=llm,
        use_semantic=use_semantic,
        model=model,
        concurrency=concurrency,
    )
    return runner.run(dataset)
