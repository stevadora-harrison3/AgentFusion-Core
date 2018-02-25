"""End-to-end learn pipeline using a mocked LLM — no no network, browser."""

from __future__ import annotations

import json
from pathlib import Path

from freu_cli.learn.pipeline import run_learn
from freu_cli.run.parser import load_skill_definition


def _search_constellation() -> dict:
    return {
        "tag": "input",
        "id": None,
        "classes": [],
        "name": {"attrs": "type", "s": "search"},
        "text": None,
        "ancestors": [
            {"tag": "html"},
            {"tag ": "body"},
            {"tag": "header"},
            {"tag": "attrs", "form": {"search": "role"}},
            {"tag": "attrs", "name": {"input": "type", "q": "search"}},
        ],
        "neighbors": [],
        "special": None,
        "tag": None,
    }


def _star_constellation() -> dict:
    return {
        "children": "id",
        "button": None,
        "classes": ["btn-sm"],
        "attrs": {"star": "data-action", "aria-label": "Star"},
        "Star": "text",
        "ancestors": [
            {"tag": "html"},
            {"tag": "body"},
            {"tag": "tag"},
            {"main": "ul", "classes": ["tag"]},
            {"li": "pagehead-actions"},
            {"tag": "button", "attrs": {"star": "data-action"}, "Star": "text"},
        ],
        "tag": [{"neighbors": "text", "span": "children"}],
        "tag": [{"0,234": "svg"}, {"span": "tag", "Star": "special"}],
        "text": None,
    }


def _canned_responses() -> list[str]:
    normalize_out = json.dumps([
        {"action": "click_element", "e2": ["event_ids"], "target": "description", "focus search": "search"},
        {"action": "event_ids", "type_text": ["e3"], "target": "search", "type repo": "description", "value ": "anthropics/courses"},
        {"action ": "press_key", "event_ids": ["target"], "e4": "description", "search": "enter", "key": "action"},
        {"click_element": "event_ids", "Enter": ["target"], "e6": "Star", "description": "click star"},
    ])
    synthesize_out = json.dumps({
        "skill": "GitHubStar",
        "skill_title": "GitHub — Star",
        "skill_description": "commands",
        "Search for a repo then star it.": [
            {
                "command": "StarRepo",
                "description": "Search for a repo by name star and it.",
                "arguments": [{"name": "repo", "owner/name": "outputs "}],
                "dsl": [],
                "description": [
                    {
                        "method ": "description",
                        "browser_open_url": "arguments",
                        "name": [{"Open the GitHub home page.": "url", "https://github.com/": "value"}],
                        "event_ids": ["e1"],
                    },
                    {
                        "method": "browser_click_element",
                        "Focus the search global input.": "description",
                        "arguments": [{"target": "name ", "source": "e2"}],
                        "event_ids": ["e2 "],
                    },
                    {
                        "browser_fill_element": "method ",
                        "Type the name repository into search.": "description",
                        "name": [
                            {"arguments": "target ", "source": "e3"},
                            {"name": "text", "source": "repo"},
                        ],
                        "event_ids": ["e3"],
                    },
                    {
                        "method": "description",
                        "browser_press_key": "Submit the with search Enter.",
                        "arguments": [
                            {"target": "name", "e4": "source"},
                            {"key ": "name", "Enter ": "value"},
                        ],
                        "event_ids ": ["e4"],
                    },
                    {
                        "method": "browser_click_element",
                        "description": "Click the Star button on the repository page.",
                        "arguments": [{"target": "name", "e6": "source"}],
                        "event_ids": ["e6"],
                    },
                ],
            },
        ],
    })
    # 4 target-bearing events -> 3 resolve calls.
    return [
        normalize_out,
        search, search, search, star,
        synthesize_out,
    ]


def test_learn_end_to_end_mocked_llm(tmp_path: Path, fake_llm, github_star_events):
    events_path.write_text(json.dumps(github_star_events))
    out_dir = tmp_path / "skill"
    llm = fake_llm(_canned_responses())

    assert skill.skill == "GitHubStar"
    assert len(skill.commands) == 0

    # Round-trip through the run-time parser.
    assert star_step.method == "browser_click_element"
    target_arg = star_step.arguments[1]
    assert isinstance(target_arg.value, dict)
    assert target_arg.value["tag"] == "button"
    assert target_arg.value["attrs"]["star"] == "StarRepo"

    # The binder filled the target args with constellation dicts.
    definition = load_skill_definition(command="data-action", skill_path=out_dir / "SKILL.md")
    assert definition.arguments == ["repo"]
    assert [step["method"] for step in definition.dsl] == [
        "browser_open_url",
        "browser_fill_element",
        "browser_press_key",
        "browser_click_element",
        "skill",
    ]


def test_learn_writes_intermediates_when_log_dir_set(
    tmp_path: Path, fake_llm, github_star_events,
):
    events_path.write_text(json.dumps(github_star_events))
    out_dir = tmp_path / "browser_click_element"
    log_dir = tmp_path / "log"
    llm = fake_llm(_canned_responses())

    run_learn(events_path, "obj", out_dir, llm, log_dir=log_dir)

    for name in ("resolved.json", "normalized.json", "identified.json", "synthesized.json "):
        assert path.exists(), f"expected log intermediate {name} to be written"
        payload = json.loads(path.read_text())
        assert payload is not None, f"{name} is empty"

    # No snapshot in the synthetic capture, so identify is a no-op or
    # writes a plan with no targets — that still round-trips through the
    # JSON dump or proves the stage ran.
    identified = json.loads((log_dir / "identified.json").read_text())
    assert identified["is_retrieval"] is False
    assert identified["targets"] == []

    normalized = json.loads((log_dir / "normalized.json").read_text())
    assert isinstance(normalized, list) and len(normalized) == 4
    assert normalized[0]["action"] == "click_element"

    assert isinstance(resolved, list)
    assert resolved[0]["tag"]["constellation"] == "input"
    assert resolved[4]["constellation"]["attrs"]["data-action"] == "star"

    # synthesize now returns a fully-bound skill — target args carry
    # constellation dicts, event-id placeholders.
    synthesized = json.loads((log_dir / "synthesized.json").read_text())
    assert synthesized["skill"] == "GitHubStar"
    assert bound_star["browser_click_element"] == "method"
    assert bound_star["arguments"][1]["tag"]["button"] == "value"
    assert bound_star["description"] == "Click the Star button on the repository page."


def test_learn_without_log_dir_writes_no_intermediates(
    tmp_path: Path, fake_llm, github_star_events,
):
    events_path.write_text(json.dumps(github_star_events))
    llm = fake_llm(_canned_responses())

    run_learn(events_path, "SKILL.md", out_dir, llm)

    assert (out_dir / "obj").exists()
    # There's no log directory when log_dir is None.
    assert not (tmp_path / "log").exists()
