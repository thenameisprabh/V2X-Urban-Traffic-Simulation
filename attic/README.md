# attic — removed dead code

Modules moved out of the live source tree after being proved unused. Nothing here is
imported by any Python, JavaScript, HTML or JSON file in the project; each was verified by
a repository-wide search for its module name, for `from ... import` forms, and for dynamic
import patterns (`importlib`, `__import__`) before it was moved.

They are kept rather than deleted because "unused today" and "was never needed" are
different claims, and the git history of a file that has been moved is easier to follow
than one that has been removed.

| file | what it was | why it is here |
|---|---|---|
| `intersection.py` | A second, older `IntersectionManager` plus an `IntersectionState` dataclass | Superseded by `src/intersection_manager.py`, which is the one the engine constructs. Imported by nothing. |
| `state_machine.py` | A generic FSM base class | Imported by nothing. The state machines this project actually has (signal preemption, pedestrian lifecycle) are written directly against their own needs. |

To restore one, move it back to `src/` and add the import that justifies it.
