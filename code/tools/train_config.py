"""Shared YAML training-config loader and argparse integration."""

import argparse
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import yaml

SECTIONS: Tuple[str, ...] = ("dataset", "model", "train", "eval", "out", "parallel")

_IGNORED_ACTION_TYPES = (
    argparse._HelpAction,
    argparse._SubParsersAction,
    argparse._VersionAction,
)


def find_config_path(
    argv: Optional[Sequence[str]] = None, flag: str = "--config"
) -> Optional[str]:
    """Scan ``argv`` for ``flag`` before any parser exists.

    Returns ``None`` when absent. Supports ``--config X`` and ``--config=X``.
    Raises ``SystemExit`` if the flag has no value or appears more than once.
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    found: Optional[str] = None
    i = 0
    prefix = flag + "="
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--":
            break
        if tok == flag:
            if found is not None:
                raise SystemExit(f"Duplicate {flag} flag in arguments")
            if i + 1 >= len(tokens):
                raise SystemExit(f"{flag} requires a path value")
            val = tokens[i + 1]
            if not val or val.startswith("-"):
                raise SystemExit(f"{flag} requires a non-empty path value, got {val!r}")
            found = val
            i += 2
            continue
        if tok.startswith(prefix):
            if found is not None:
                raise SystemExit(f"Duplicate {flag} flag in arguments")
            val = tok[len(prefix):]
            if not val:
                raise SystemExit(f"{flag} requires a non-empty path value")
            found = val
        i += 1
    return found


def find_cli_options(argv: Optional[Sequence[str]] = None) -> Set[str]:
    """Return all option strings (e.g. ``'--out'``, ``'-n'``) present in ``argv``."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    opts: Set[str] = set()
    for tok in tokens:
        if tok == "--":
            break
        if tok.startswith("--"):
            opts.add(tok.split("=", 1)[0])
        elif tok.startswith("-") and len(tok) > 1:
            opts.add(tok[:2])
    return opts


def load_train_config(path: str) -> Dict[str, Dict[str, Any]]:
    """Read and validate a sectioned training YAML file.

    Returns ``{section: {key: value}}``. Raises ``SystemExit`` with the file
    path and reason if the file does not exist, is empty, or has invalid
    structure/sections.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
    except FileNotFoundError:
        raise SystemExit(f"Training config not found: {path}")
    except OSError as exc:
        raise SystemExit(f"Failed to read training config {path}: {exc}")
    except yaml.YAMLError as exc:
        raise SystemExit(f"Invalid YAML in training config {path}: {exc}")

    if raw is None:
        raise SystemExit(f"Training config is empty: {path}")
    if not isinstance(raw, dict):
        raise SystemExit(
            f"Training config {path} must be a YAML mapping at top level, got {type(raw).__name__}"
        )

    cfg: Dict[str, Dict[str, Any]] = {}
    for sec, val in raw.items():
        if sec not in SECTIONS:
            raise SystemExit(
                f"Unknown section {sec!r} in training config {path}. "
                f"Allowed sections: {', '.join(SECTIONS)}"
            )
        if not isinstance(val, dict):
            raise SystemExit(
                f"Section {sec!r} in training config {path} must be a mapping, "
                f"got {type(val).__name__}"
            )
        cfg[sec] = dict(val)
    return cfg


def flatten_config(cfg: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Flatten ``{section: {key: value}}`` into ``{key: value}``.

    Raises ``SystemExit`` if the same key appears in more than one section.
    """
    flat: Dict[str, Any] = {}
    seen_in: Dict[str, str] = {}
    for sec, kv in cfg.items():
        for k, v in kv.items():
            if k in seen_in:
                raise SystemExit(
                    f"Duplicate config key {k!r} found in both "
                    f"{seen_in[k]!r} and {sec!r}"
                )
            seen_in[k] = sec
            flat[k] = v
    return flat


def _collect_parser_actions(
    parsers: Tuple[argparse.ArgumentParser, ...],
) -> Dict[str, List[Tuple[argparse.ArgumentParser, argparse.Action]]]:
    """Map config key names to ``(parser, action)`` pairs across all parsers."""
    key_map: Dict[str, List[Tuple[argparse.ArgumentParser, argparse.Action]]] = {}
    for parser in parsers:
        for action in parser._actions:
            if isinstance(action, _IGNORED_ACTION_TYPES):
                continue
            if not action.option_strings:
                continue
            keys = set()
            long_opts = [opt for opt in action.option_strings if opt.startswith("--")]
            if long_opts:
                for opt in long_opts:
                    keys.add(opt[2:].replace("-", "_"))
            else:
                keys.add(action.dest)
            for k in keys:
                key_map.setdefault(k, []).append((parser, action))
    return key_map


def _convert_value(
    key: str, val: Any, action: argparse.Action, source: str
) -> Any:
    """Convert and validate a single config value against an argparse Action."""
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        if not isinstance(val, bool):
            raise SystemExit(
                f"Config key {key!r} in {source} must be a boolean (true/false), "
                f"got {type(val).__name__}: {val!r}"
            )
        return val

    is_multi = action.nargs in ("+", "*") or (
        isinstance(action.nargs, int) and action.nargs > 1
    )
    if is_multi:
        items = list(val) if isinstance(val, (list, tuple)) else [val]
        if action.nargs == "+" and len(items) == 0:
            raise SystemExit(
                f"Config key {key!r} in {source} requires at least one item"
            )
        converted_items: List[Any] = []
        for item in items:
            converted_item = _convert_scalar(key, item, action, source)
            converted_items.append(converted_item)
        return converted_items

    return _convert_scalar(key, val, action, source)


def _convert_scalar(
    key: str, val: Any, action: argparse.Action, source: str
) -> Any:
    """Convert and validate a scalar value against action.type and action.choices."""
    converted = val
    if action.type is not None:
        if isinstance(val, bool) and action.type in (int, float):
            raise SystemExit(
                f"Config key {key!r} in {source} expected {action.type.__name__}, "
                f"got bool: {val!r}"
            )
        try:
            converted = action.type(val)
        except (ValueError, TypeError) as exc:
            raise SystemExit(
                f"Invalid value for config key {key!r} in {source}: {val!r} ({exc})"
            )

    if action.choices is not None and converted not in action.choices:
        choices_str = ", ".join(repr(c) for c in action.choices)
        raise SystemExit(
            f"Invalid choice for config key {key!r} in {source}: {converted!r}. "
            f"Allowed choices: {choices_str}"
        )
    return converted


def apply_config(
    cfg: Dict[str, Dict[str, Any]],
    *parsers: argparse.ArgumentParser,
    source: str,
    argv: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Set each config key as the default on matching argparse actions.

    Options explicitly present in ``argv`` are suppressed from default
    overwriting so subparsers cannot clobber parent CLI arguments.
    Raises ``SystemExit`` on duplicate keys across sections, unknown keys,
    type conversion errors, or invalid choices.
    """
    cli_opts = find_cli_options(argv)
    cli_dests: Set[str] = set()
    for parser in parsers:
        for action in parser._actions:
            if isinstance(action, _IGNORED_ACTION_TYPES):
                continue
            if any(opt in cli_opts for opt in action.option_strings):
                cli_dests.add(action.dest)

    if cli_dests:
        for parser in parsers:
            for action in parser._actions:
                if action.dest in cli_dests:
                    action.default = argparse.SUPPRESS
                    if action.required:
                        action.required = False
            for dest in cli_dests:
                parser._defaults.pop(dest, None)

    if not cfg:
        return {}

    flat = flatten_config(cfg)
    key_map = _collect_parser_actions(parsers)
    valid_keys = sorted(key_map.keys())

    applied: Dict[str, Any] = {}
    for key, raw_val in flat.items():
        if key not in key_map:
            raise SystemExit(
                f"Unknown config key {key!r} in {source}. "
                f"Valid keys: {', '.join(valid_keys)}"
            )
        targets = key_map[key]
        converted_val = None
        for parser, action in targets:
            converted_val = _convert_value(key, raw_val, action, source)
            if action.dest in cli_dests:
                continue
            action.default = converted_val
            if action.required:
                action.required = False
            parser.set_defaults(**{action.dest: converted_val})
        applied[key] = converted_val
    return applied


def resolved_config_yaml(
    cfg: Dict[str, Dict[str, Any]],
    args: argparse.Namespace,
    *parsers: argparse.ArgumentParser,
) -> str:
    """Render the resolved configuration (YAML overridden by CLI args) as YAML.

    When ``parsers`` are provided, maps each config key to ``action.dest`` and
    skips keys that do not exist on ``args`` (e.g. belonging to another subcommand).
    """
    key_to_dest: Dict[str, str] = {}
    if parsers:
        key_map = _collect_parser_actions(parsers)
        for k, targets in key_map.items():
            key_to_dest[k] = targets[0][1].dest

    resolved: Dict[str, Dict[str, Any]] = {}
    for sec, kv in cfg.items():
        sec_out: Dict[str, Any] = {}
        for k, v in kv.items():
            dest = key_to_dest.get(k, k)
            if parsers and not hasattr(args, dest):
                continue
            sec_out[k] = getattr(args, dest, v)
        if sec_out or not parsers:
            resolved[sec] = sec_out
    return yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True)
