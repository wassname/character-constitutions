"""Recipes with separate filters rather than one reviewer and checker."""
from ..edit import Edit
from ..export import Export
from ..generate import Generate, Requests
from ..inputs.seeds import Seeds
from ..pipe import Pipe
from .author_filters import AuthorFilters
from .checks import Jev, Regex
from .decides import Decides
from .decision_order import DecisionOrder
from .judges.factcheck import FactCheck
from .judges.judge import Judge
from .judges.trace_judge import TraceJudge


def plain_pipeline(config: dict) -> Pipe:
    steps = Seeds() >> Requests() >> Generate() >> Regex()
    edits = Pipe([Edit()])
    if config['edit']['second_pass']:
        edits >>= Edit('edit2', second_pass=True)
    filters = Jev() >> Judge()
    if config['decides']['enabled']:
        filters >>= Decides()
    if config['decision_order']['enabled']:
        filters >>= DecisionOrder()
    if config['filters']:
        filters >>= AuthorFilters()
    steps >>= (edits >> filters) if config['edit_first'] else (filters >> edits)
    if config['factcheck']['enabled']:
        steps >>= FactCheck()
    if config['trace_judge']['enabled']:
        steps >>= TraceJudge()
    return steps >> Export()
