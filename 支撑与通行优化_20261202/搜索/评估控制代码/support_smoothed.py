"""Use terminal heading damping on the selected recovery-support controller."""
from .brace_control import Controller as SupportController
from .command_filter import CommandFilterMixin


class Controller(CommandFilterMixin, SupportController):
    pass

