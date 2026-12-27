"""Tests of the EEG research agents: model, tools, scope and Sponsor stops are as approved on 2026-12-25."""

import json
from pathlib import Path

import pytest
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
AGENTS_FOLDER = REPOSITORY_ROOT / ".claude" / "agents" / "research-eeg"
SKILLS_FOLDER = REPOSITORY_ROOT / ".claude" / "skills"
SPONSOR_ONLY_COMMANDS = ("freeze-checklist", "sponsor-decide", "mark-key")

# Agent → model, has a shell, registry commands its shell may run
APPROVED = {
    "eeg-problem-identifier": ("opus", ""),
    "eeg-literature-searcher": ("haiku", ""),
    "eeg-source-validator": ("sonnet", "add-source add-evidence find"),
    "eeg-critic": ("opus", "critique check find"),
    "eeg-pipeline-designer": ("opus", "find"),
    "eeg-evidence-documenter": ("sonnet", "check render find"),
}


def read_agent(agent_name):
    """Return (settings, prompt) of one agent file."""
    _, settings, prompt = (AGENTS_FOLDER / f"{agent_name}.md").read_text(encoding="utf-8").split("---\n", 2)
    return yaml.safe_load(settings), prompt


def test_exactly_the_approved_agents_exist():
    assert {path.stem for path in AGENTS_FOLDER.glob("*.md")} == set(APPROVED)


@pytest.mark.parametrize("agent_name", APPROVED)
def test_model_tools_and_shell_limits(agent_name):
    settings, _ = read_agent(agent_name)
    model, commands = APPROVED[agent_name]
    tools = settings["tools"].split(", ")
    assert (settings["name"], settings["model"]) == (agent_name, model)
    assert "evidence-registry" in settings["skills"]
    assert "Agent" not in tools
    assert ("Write" in tools or "Edit" in tools) == (agent_name == "eeg-evidence-documenter")
    assert ("Bash" in tools) == bool(commands)
    if commands:
        guard_command = settings["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
        assert guard_command.endswith(f'guard_agent_bash.py" {commands}')
        assert not any(command in guard_command for command in SPONSOR_ONLY_COMMANDS)


def test_critic_works_at_extra_high_effort_in_two_passes():
    settings, prompt = read_agent("eeg-critic")
    assert settings["effort"] == "xhigh"
    assert "PASS 1, CHECKLIST" in prompt and "PASS 2, BREAK" in prompt and "WOULD RULE OUT" in prompt


def test_every_prompt_has_the_same_eeg_block_and_its_own_limits():
    prompts = {agent_name: read_agent(agent_name)[1] for agent_name in APPROVED}
    assert len({prompt.split("# EEG block")[1] for prompt in prompts.values()}) == 1
    for prompt in prompts.values():
        for part in ("JOB:", "HAND OVER", "LIMITS:", "STOP AND REPORT IF:", "SCOPE.", "HARD LIMITS.", "NEVER IGNORE:",
                     "UNPROVEN.", "OUT OF SCOPE"):
            assert part in prompt


def test_hard_limits_match_the_config():
    config = yaml.safe_load((REPOSITORY_ROOT / "config" / "session.yaml").read_text(encoding="utf-8"))
    _, prompt = read_agent("eeg-critic")
    assert " ".join(config["eeg_channel_names"]) in prompt
    assert f"{config['eeg_sampling_rate_hz']} Hz" in prompt
    assert f"{config['eeg_window_length_s']} s, step {config['activity_step_s']} s" in prompt
    assert f"every {config['activity_step_s'] * 1000:.0f} ms, under {config['max_latency_ms']} ms" in prompt


def test_standing_checklist_is_complete_and_decided():
    items = json.loads((REPOSITORY_ROOT / "Documentation/References/checklists/EEG-standing.json")
                       .read_text(encoding="utf-8"))["items"]
    assert [item["id"] for item in items] == [f"H{number}" for number in range(1, 7)] + [f"N{number}" for number in range(1, 9)]
    assert all(item["sponsor"] == "keep" and item["would_rule_out"] for item in items)


def test_research_skill_stops_twice_for_the_sponsor():
    skill_text = (SKILLS_FOLDER / "research" / "SKILL.md").read_text(encoding="utf-8")
    assert skill_text.count("**STOP: the Sponsor confirms") == 2
