class UserError(Exception):
    """An operation could not complete for a reason useful to its caller."""

    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status