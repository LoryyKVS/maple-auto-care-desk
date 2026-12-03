# budget.py -- block 2: a token budget that is RESERVED before each call, so a call that could pass it is never sent.
class BudgetExceeded(Exception):
    pass


class Budget:
    def __init__(self, limit):
        self.limit = limit
        self.used = 0

    def reserve(self, estimate):
        """Raise if a call that may cost `estimate` tokens could push the total past the limit."""
        if self.used + estimate > self.limit:
            raise BudgetExceeded(f"next call needs up to {estimate} tokens, only {self.limit - self.used} of {self.limit} left")

    def charge(self, tokens):
        self.used += tokens
