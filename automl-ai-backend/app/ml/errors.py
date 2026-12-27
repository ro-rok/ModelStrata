"""Errors whose message can be shown to the person using the app as it is."""


class PipelineError(Exception):
    """Something about the data or the recipe makes the request impossible."""

    def __init__(self, message: str, code: str = "PIPELINE_ERROR", step_id: str | None = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.step_id = step_id
