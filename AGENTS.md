# TorchSystem contributor guidelines

These instructions apply throughout the repository. Match the style of the surrounding
code and prefer backward compatibility when practical.

## Code style and naming

- Read the nearby implementation and tests before editing. Keep changes focused and
  avoid unrelated renaming, reformatting, or new abstractions.
- Use descriptive, complete English words for new identifiers, including local variables,
  parameters, and test helpers. Avoid abbreviations and single-letter names. Prefer
  `dependency`, `configuration`, `message`, and `function` over `dep`, `cfg`, `msg`, and `fn`.
- Use `snake_case` for new functions, methods, parameters, and variables, `PascalCase` for
  classes, and `UPPER_CASE` for constants. Prefix private helpers with an underscore.
- Avoid renaming established public names such as `gethash` solely for style. Follow
  names required by Python, PyTorch, and other interfaces.
- Follow the Ruff configuration in `pyproject.toml`, including the 100-character line limit.

## Type hints

- Annotate parameters and return values on new or changed functions and methods, including
  private helpers. Omit obvious `self` and `cls` annotations. Use `-> None` where appropriate.
- Use Python 3.12-compatible syntax such as `list[str]` and `Model | None`. Prefer precise
  types over `Any`. Annotate attributes and local variables when inference is unclear.
- Preserve callable signatures and return types through decorators. Consider how changes
  to public annotations affect existing callers.

## Public API and behavior

- Prefer compatible changes. You may make breaking changes within the requested scope
  without separate approval when the benefit justifies the migration cost. Respect any
  explicit compatibility requirements from the user.
- Check the impact on imports, re-exports, positional and keyword arguments, defaults,
  return values, and documented exceptions.
- Keep ProdCon synchronous for internal events. Keep PubSub one-way and concurrent, with
  string topics and support for both synchronous and asynchronous subscribers.
- Pay particular attention to dependency overrides, resource lifetimes, model fingerprints,
  and existing checkpoints. Document how to migrate affected data.
- Use aliases or a deprecation period when they ease migration at reasonable cost. Both
  are optional. Summarize each breaking change, its rationale, and how callers can adapt.

## Verification

- Add regression tests for bug fixes. Verify that unaffected callers still work. For
  intentional API changes, update callers in the repository, tests, documentation, and
  examples in the same change.
- Run the affected tests while developing. Before submitting Python changes, run the
  repository checks and report any checks that could not run.

```bash
poetry run ruff check
poetry run ruff format --check
poetry run mypy torchsystem
poetry run coverage run -m pytest
poetry run coverage report
```
