"""MLE-bench task extension that grades the immutable attempt artifact."""

from pathlib import Path

from mlebench.grade import validate_submission

from dojo.core.interpreters.base import ExecutionResult
from dojo.core.tasks.constants import AUX_EVAL_INFO, EXECUTION_OUTPUT, TEST_FITNESS, VALIDATION_FITNESS, VALID_SOLUTION, VALID_SOLUTION_FEEDBACK
from dojo.tasks.mlebench.evaluate import evaluate_submission
from dojo.tasks.mlebench.task import MLEBenchTask, parse_report
from dojo.utils.code_parsing import extract_code


class ArchivedMLEBenchTask(MLEBenchTask):
    def step_task(self, state, action):
        try:
            solution = extract_code(action)
        except Exception as error:
            output = ExecutionResult.get_empty()
            output.term_out = [f"Invalid solution: {error}"]
            return state, {EXECUTION_OUTPUT: output, VALIDATION_FITNESS: None, VALID_SOLUTION: False}
        interpreter = state["solver_interpreter"]
        return state, self._execute_and_grade(solution, interpreter)

    def evaluate_fitness(self, solution=None, state=None, interpreter=None, aux_info=None):
        if interpreter is None:
            if state is None or "solver_interpreter" not in state:
                raise ValueError("An execution pool interpreter is required")
            interpreter = state["solver_interpreter"]
        return self._execute_and_grade(solution, interpreter)

    def _execute_and_grade(self, solution, interpreter):
        output = interpreter.run(solution, file_name=self._solution_script)
        feedback = {EXECUTION_OUTPUT: output, VALID_SOLUTION: False}
        result = interpreter.last_result
        if output.exit_code != 0 or output.timed_out or result is None:
            return feedback
        artifact = result["artifacts"].get(self.cfg.submission_fname)
        if artifact is None:
            feedback[VALID_SOLUTION_FEEDBACK] = "No fresh submission artifact was produced"
            return feedback
        submission = Path(artifact)
        valid, message = validate_submission(submission, self.competition)
        feedback[VALID_SOLUTION] = valid
        feedback[VALID_SOLUTION_FEEDBACK] = message
        if valid:
            grading_directory = Path(self.cfg.results_output_dir) / result["execution_id"]
            grading_directory.mkdir(parents=True, exist_ok=True)
            score, report = evaluate_submission(submission, Path(self.cfg.cache_dir), self.cfg.name, grading_directory)
            feedback[TEST_FITNESS] = score
            feedback[AUX_EVAL_INFO] = parse_report(report)
        return feedback
