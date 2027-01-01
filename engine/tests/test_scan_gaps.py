from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from open_kritt_engine import worker as worker_module
from open_kritt_engine.models import Step, StepResultRow, Workflow
from open_kritt_engine.post_processing import PostProcessor
from open_kritt_engine.queue import build_pending_jobs, can_skip_failed_job, max_failed_jobs
from open_kritt_engine.worker import StepExecutionError, StepRetriesExhausted, Worker

TABLE = "workflows.step_results"
ROOT = (1, 0, None, 1)


def make_step(step_id, depth, *, last=False, consumes_all=False):
    return Step(step_id, "prompt", "{}", None, depth, True, last, TABLE, 0, consumes_all=consumes_all)


WORKFLOW = Workflow(1, "workflow", (make_step(1, 0), make_step(2, 1, last=True)))
RESULTS = {ROOT: [StepResultRow(i, 1, 0, None, 1, {"item": i}) for i in (10, 11, 12)]}


def make_scan(**configuration):
    return {
        "id": 1,
        "workflow_id": 1,
        "repo_full": "owner/repo",
        "commit_sha": "HEAD",
        "repo_scope": "all",
        "status": "running",
        "configuration": configuration,
    }


class GapDb:
    def __init__(self, scan, *, completed=(), skipped=()):
        self.scan = scan
        self.completed = {ROOT, *completed}
        self.skipped = set(skipped)
        self.gaps_recorded = False

    @contextmanager
    def connect(self):
        yield SimpleNamespace(commit=lambda: None)

    def load_workflow(self, _conn, _id):
        return WORKFLOW

    def load_scan(self, _conn, _id):
        return dict(self.scan)

    def load_completed_metadata(self, _conn, _id):
        return set(self.completed)

    load_claimed_metadata = load_completed_metadata

    def load_skipped_metadata(self, _conn, _id):
        return set(self.skipped)

    def load_step_results(self, _conn, _id):
        return RESULTS

    def set_scan_status_if_current(self, _conn, _id, current, status):
        assert self.scan["status"] == current
        self.scan["status"] = status
        return True

    def load_vulnerabilities(self, _conn, _id):
        return []

    def record_scan_gaps(self, _conn, _id):
        self.gaps_recorded = True


def make_worker(db, failing):
    worker = Worker.__new__(Worker)
    worker.db = db
    worker.config = SimpleNamespace(data_dir="/tmp")
    worker._worker_can_pick_job = lambda _id: True
    worker._new_scan_container_allowed = lambda _id: True
    worker._ensure_scan_cache_prewarmed = lambda *_args, **_kwargs: False
    worker._harness_for_model_selection = lambda _selection: None
    worker.post_processor = PostProcessor(worker.config, db)
    worker.ran = []

    def execute_job(*, job, **_kwargs):
        key = (job.step.id, job.state.prev_id, job.state.prev_table, job.state.repeat_run)
        worker.ran.append(job.state.prev_id)
        if job.state.prev_id in failing:
            db.skipped.add(key)
            raise StepRetriesExhausted("blocked")
        db.completed.add(key)
        return True

    worker.execute_job = execute_job
    return worker


def run_until_done(worker, db):
    for _ in range(10):
        if db.scan["status"] == "completed":
            return
        worker.process_scan(dict(db.scan))
    pytest.fail("scan did not complete")


@pytest.mark.parametrize(
    ("value", "expected"), [(None, 0), (3, 3), ("2", 2), (-1, 0), (True, 0), ("x", 0), (float("inf"), 0)]
)
def test_max_failed_jobs_reads_only_usable_counts(value, expected):
    assert max_failed_jobs({"configuration": {"max_failed_jobs": value}}) == expected


def test_scan_finishes_the_other_jobs_and_records_the_gap():
    db = GapDb(make_scan(max_failed_jobs=1))
    worker = make_worker(db, failing={11})

    run_until_done(worker, db)

    assert worker.ran == [10, 11, 12]
    assert db.gaps_recorded


@pytest.mark.parametrize(("limit", "failing"), [(0, {10}), (1, {10, 11})])
def test_scan_still_fails_past_the_limit(limit, failing):
    db = GapDb(make_scan(max_failed_jobs=limit))
    worker = make_worker(db, failing)

    with pytest.raises(StepRetriesExhausted):
        run_until_done(worker, db)

    assert len(worker.ran) == limit + 1
    assert not db.gaps_recorded


def test_other_execution_errors_still_fail_the_scan():
    db = GapDb(make_scan(max_failed_jobs=5))
    worker = make_worker(db, failing=set())

    def broken_workspace(**_kwargs):
        raise StepExecutionError("workspace setup failed")

    worker.execute_job = broken_workspace
    with pytest.raises(StepExecutionError, match="workspace setup failed"):
        worker.process_scan(dict(db.scan))


def test_gaps_are_refused_where_later_work_needs_the_output():
    first, middle, last = make_step(1, 0), make_step(2, 1), make_step(3, 2, last=True)
    batch = make_step(4, 3, last=True, consumes_all=True)

    assert not can_skip_failed_job(Workflow(1, "w", (first, middle, last)), first)
    assert can_skip_failed_job(Workflow(1, "w", (first, middle, last)), middle)
    assert not can_skip_failed_job(Workflow(1, "w", (first, middle, last, batch)), middle)
    assert can_skip_failed_job(Workflow(1, "w", (first, middle, last, batch)), batch)


def test_failed_repeat_keeps_earlier_output_and_stops_later_repeats():
    workflow = Workflow(1, "w", (make_step(1, 0), make_step(2, 1), make_step(3, 2, last=True)))
    results = {
        ROOT: [StepResultRow(10, 1, 0, None, 1, {})],
        (2, 10, TABLE, 1): [StepResultRow(20, 2, 10, TABLE, 1, {})],
    }

    jobs = build_pending_jobs(
        scan=make_scan(repeat_runs=3),
        workflow=workflow,
        completed={ROOT, (1, 0, None, 2), (1, 0, None, 3), (2, 10, TABLE, 1)},
        skipped={(2, 10, TABLE, 2)},
        step_results=results,
    )

    assert [(job.step.id, job.state.prev_id, job.state.repeat_run) for job in jobs] == [(3, 20, 1)]


def test_rate_limits_are_not_treated_as_gaps():
    assert not issubclass(worker_module.RateLimitExhausted, StepRetriesExhausted)
