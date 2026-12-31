"""Plan resolution: effort-tier math, passthrough, per-LLM timeout, search merge, tool params.

These drive the public ``resolve_plan`` against small catalogs — the same path the API uses — so
the effort ladder and provider-param assembly are covered as behavior, not via private helpers.
"""

from __future__ import annotations

from textwrap import dedent

import pytest
import yaml

from mom.config.resolve import resolve_catalog
from mom.config.schema import Config
from mom.config.types import EffortLevel
from mom.domain.errors import InvalidRequestError
from mom.domain.request import ChatRequestIR, ImagePart, MessageIR, Sampling, TextPart, ToolSpec
from mom.engine.plan import resolve_plan


CONFIG = """
version: 2
llms:
  fast:  { model: openai/fast }
  deep:  { model: openai/deep, timeout: 90s }
  synth: { model: openai/synth }
  synth2: { model: openai/synth2 }
  seeker:
    model: openai/seeker
    params: { tools: [{ type: web_search_preview }] }
    search: { tools: [{ type: extra }], web_search_options: { search_context_size: high } }
ensembles:
  tiered:
    effort_tiers: [low, high]
    default_tier: low
    members:
      - { llm: fast, effort: { low: "off", high: high } }
      - { llm: deep, effort: pass }
      - { llm: seeker, as: extra, effort: { low: skip, high: high } }
    synthesizer: { llm: synth, prompt: p, effort: { low: low, high: xhigh } }
  search_ens:
    members: [{ llm: seeker }]
    synthesizer: { llm: synth, prompt: p }
  filtered:
    members:
      - { llm: fast }
      - { llm: deep, as: deep2 }
      - { llm: seeker }
    synthesizer: { llm: synth, prompt: p }
  passthru:
    strategy: passthrough
    members: [fast]
    synthesizer: { llm: synth, prompt: p }
prompts:
  p: "synthesize"
"""


def _catalog():
    return resolve_catalog(Config.model_validate(yaml.safe_load(dedent(CONFIG))))


def _ir(model: str = "tiered", **overrides) -> ChatRequestIR:
    base = {"model": model, "messages": (MessageIR(role="user", content="hi"),)}
    base.update(overrides)
    return ChatRequestIR(**base)


def _member(plan, identity: str):
    return next(m for m in plan.members if m.identity == identity)


def test_default_tier_applies_when_client_sends_no_effort():
    plan = resolve_plan(_catalog(), _ir(effort=None))

    assert plan.tier is EffortLevel.LOW  # the ensemble default_tier
    # "off" cell -> no reasoning param; "pass" cell with no client effort -> also nothing.
    assert "reasoning_effort" not in _member(plan, "fast").spec.params
    assert "reasoning_effort" not in _member(plan, "deep").spec.params
    # Synthesizer's low-tier cell is a concrete level.
    assert plan.synth.params["reasoning_effort"] == "low"
    # Per-LLM timeout overrides the global default.
    assert _member(plan, "deep").spec.timeout_seconds == 90.0


def test_client_effort_selects_tier_and_passthrough_relays_it():
    plan = resolve_plan(_catalog(), _ir(effort="high"))

    assert plan.tier is EffortLevel.HIGH
    assert _member(plan, "fast").spec.params["reasoning_effort"] == "high"
    # "pass" relays the client's requested (normalized) effort to this member.
    assert _member(plan, "deep").spec.params["reasoning_effort"] == "high"
    assert plan.synth.params["reasoning_effort"] == "xhigh"


def test_client_effort_snaps_to_nearest_defined_tier():
    # "minimal" is below both tiers -> nearest is the lowest defined tier (low).
    plan = resolve_plan(_catalog(), _ir(effort="minimal"))
    assert plan.tier is EffortLevel.LOW


def test_invalid_client_effort_is_rejected():
    with pytest.raises(InvalidRequestError, match="invalid reasoning effort"):
        resolve_plan(_catalog(), _ir(effort="lightspeed"))


def test_web_search_merges_provider_tools_into_member_params():
    plan = resolve_plan(_catalog(), _ir(model="search_ens", web_search=True))

    params = _member(plan, "seeker").spec.params
    # The provider's search `tools` list is appended to the member's existing `tools`.
    assert params["tools"] == [{"type": "web_search_preview"}, {"type": "extra"}]
    # Non-list search keys are merged in wholesale.
    assert params["web_search_options"] == {"search_context_size": "high"}


def test_web_search_ignored_when_not_requested():
    plan = resolve_plan(_catalog(), _ir(model="search_ens", web_search=False))
    params = _member(plan, "seeker").spec.params
    assert params["tools"] == [{"type": "web_search_preview"}]
    assert "web_search_options" not in params


def test_tools_and_parallel_tool_calls_forwarded_to_synthesizer():
    ir = _ir(
        tools=(ToolSpec(name="lookup", description="d", parameters={"type": "object"}),),
        parallel_tool_calls=True,
    )
    plan = resolve_plan(_catalog(), ir)

    assert plan.synth.params["parallel_tool_calls"] is True
    assert plan.synth.params["tool_choice"] == "auto"
    assert isinstance(plan.synth.params["tools"], list)
    assert plan.synth.params["tools"][0]["function"]["name"] == "lookup"


# -------------------------------------------------------------------------------------------
# <<SYSTEM>> directives, end to end through resolve_plan.
# -------------------------------------------------------------------------------------------


def _ir_with_block(block: str, *, model: str = "filtered", **overrides) -> ChatRequestIR:
    return _ir(model=model, messages=(MessageIR(role="user", content=f"hi {block}"),), **overrides)


def test_exclude_removes_the_member_and_strips_the_block_from_client_messages():
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>exclude: deep2<</SYSTEM>>"))
    identities = {m.identity for m in plan.members}
    assert identities == {"fast", "seeker"}
    assert "SYSTEM" not in plan.client_messages[0]["content"]
    assert plan.client_messages[0]["content"] == "hi"


def test_exclude_by_as_alias_identity_works():
    # "deep2" is the `as:` alias; the underlying llm name "deep" is not itself a valid identity
    # to exclude on this ensemble (two members share the llm — see the next test).
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>exclude: deep2<</SYSTEM>>"))
    assert "deep2" not in {m.identity for m in plan.members}


def test_unknown_identity_is_a_notice_and_the_turn_runs_anyway():
    """A name typed from memory and missed by a character costs a seat on the panel, not the
    turn — and says so where the human will see it."""
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>exclude: nonexistent<</SYSTEM>>"))

    assert {m.identity for m in plan.members} == {"fast", "deep2", "seeker"}
    assert len(plan.notices) == 1
    assert "nonexistent" in plan.notices[0]
    assert "fast, deep2, seeker" in plan.notices[0]  # the roster, when nothing is close enough


def test_a_near_miss_notice_names_the_member_that_was_probably_meant():
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>only: fastt, deep2<</SYSTEM>>"))

    assert {m.identity for m in plan.members} == {"deep2"}  # the valid half of `only:` still holds
    assert "Did you mean 'fast'?" in plan.notices[0]


def test_an_only_that_matches_nothing_still_fails_before_any_spend():
    """The one case a notice can't cover: nothing left to run. The message carries the notice, so
    the typo is visible in the 400 too."""
    with pytest.raises(InvalidRequestError, match="min_results") as excinfo:
        resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>only: nonexistent<</SYSTEM>>"))
    assert "nonexistent" in str(excinfo.value)


def test_only_restricts_the_panel_to_named_members():
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>only: fast<</SYSTEM>>"))
    assert {m.identity for m in plan.members} == {"fast"}


def test_exclude_a_tier_skipped_member_is_a_harmless_no_op():
    # "extra" (effort: skip at the low/default tier) is validated against the FULL roster
    # (ensemble.members), not members_at(tier) — so excluding it must not 400 as "unknown member"
    # even though it's already absent from the low-tier panel for an unrelated (static) reason.
    plan = resolve_plan(
        _catalog(), _ir_with_block("<<SYSTEM>>exclude: extra<</SYSTEM>>", model="tiered")
    )
    assert {m.identity for m in plan.members} == {"fast", "deep"}


def test_quorum_below_min_results_after_exclude_is_a_pre_flight_400():
    text = dedent(CONFIG) + "\ndefaults:\n  fanout: { min_results: 3 }\n"
    config = resolve_catalog(Config.model_validate(yaml.safe_load(text)))
    block = "<<SYSTEM>>exclude: deep2<</SYSTEM>>"
    with pytest.raises(InvalidRequestError, match="min_results"):
        resolve_plan(config, _ir_with_block(block, model="filtered"))


def test_exclude_all_members_is_a_400():
    with pytest.raises(InvalidRequestError):
        resolve_plan(
            _catalog(), _ir_with_block("<<SYSTEM>>exclude: fast, deep2, seeker<</SYSTEM>>")
        )


def test_directives_on_a_tiered_ensemble_dont_affect_normal_requests():
    # No directive present -> zero behavior change (the fast-path in _select_members).
    plan = resolve_plan(_catalog(), _ir(model="tiered"))
    assert {m.identity for m in plan.members} == {"fast", "deep"}


def test_exclude_on_a_passthrough_ensemble_is_a_notice():
    block = "<<SYSTEM>>exclude: fast<</SYSTEM>>"
    plan = resolve_plan(_catalog(), _ir_with_block(block, model="passthru"))
    assert "passthrough" in plan.notices[0]


def test_show_work_directive_overrides_the_ensemble_default():
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>show_work: inline<</SYSTEM>>"))
    assert plan.show_work == "inline"


def test_invalid_show_work_directive_keeps_the_ensemble_default_and_says_so():
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>show_work: verbose<</SYSTEM>>"))
    assert plan.show_work == "off"  # the ensemble's own setting, untouched
    assert "show_work" in plan.notices[0]
    assert "verbose" in plan.notices[0]


def test_dedupe_defaults_to_the_server_config():
    # `server.dedupe.enabled` is false in the test catalog, so a plain request does not coalesce.
    assert resolve_plan(_catalog(), _ir()).dedupe is False


def test_dedupe_directive_turns_coalescing_on_for_one_turn():
    """The point of the override: opt a duplicate-prone client into coalescing without committing
    the deployment to it."""
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>dedupe: on<</SYSTEM>>"))
    assert plan.dedupe is True


def test_dedupe_directive_can_force_a_fresh_run():
    """And the other direction: re-roll a panel instead of joining the identical run in flight."""
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>dedupe: off<</SYSTEM>>"))
    assert plan.dedupe is False


def test_dedupe_directive_accepts_the_usual_spellings():
    for value in ("on", "true", "yes", "1"):
        assert resolve_plan(
            _catalog(), _ir_with_block(f"<<SYSTEM>>dedupe: {value}<</SYSTEM>>")
        ).dedupe
    for value in ("off", "false", "no", "0"):
        assert not resolve_plan(
            _catalog(), _ir_with_block(f"<<SYSTEM>>dedupe: {value}<</SYSTEM>>")
        ).dedupe


def test_invalid_dedupe_directive_keeps_the_configured_policy_and_says_so():
    """A mistyped directive must be loud, not silent — but the turn still runs."""
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>dedupe: maybe<</SYSTEM>>"))
    assert plan.dedupe is False  # `server.dedupe.enabled`, unchanged
    assert "dedupe" in plan.notices[0]
    assert "maybe" in plan.notices[0]


def test_synthesis_caching_is_off_unless_configured():
    assert resolve_plan(_catalog(), _ir()).cache_synthesis is False


def test_cache_synth_directive_turns_it_on_for_one_turn():
    """The setting is deliberately off by default — this is the client-visible answer — so the
    per-turn switch is how you say "keep this one"."""
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>cache_synth: on<</SYSTEM>>"))
    assert plan.cache_synthesis is True


def test_cache_synth_directive_can_force_a_fresh_answer():
    text = dedent(CONFIG) + "\ncache: { synthesis: true }\n"
    catalog = resolve_catalog(Config.model_validate(yaml.safe_load(text)))
    assert resolve_plan(catalog, _ir()).cache_synthesis is True
    plan = resolve_plan(catalog, _ir_with_block("<<SYSTEM>>cache_synth: off<</SYSTEM>>"))
    assert plan.cache_synthesis is False


def test_invalid_cache_synth_directive_keeps_the_configured_policy_and_says_so():
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>cache_synth: sure<</SYSTEM>>"))
    assert plan.cache_synthesis is False
    assert "cache_synth" in plan.notices[0]
    assert "sure" in plan.notices[0]


def test_synthesis_caching_needs_the_cache_at_all():
    """`cache.enabled: false` turns off the store, so there is nowhere for an answer to land."""
    text = dedent(CONFIG) + "\ncache: { enabled: false, synthesis: true }\n"
    catalog = resolve_catalog(Config.model_validate(yaml.safe_load(text)))
    assert resolve_plan(catalog, _ir()).cache_synthesis is False


def test_synth_directive_retargets_the_synthesizer():
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>synth: synth2<</SYSTEM>>"))
    assert plan.synth.llm_name == "synth2"
    assert plan.synth.model == "openai/synth2"


def test_unknown_synth_directive_keeps_the_configured_synthesizer_and_says_so():
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>synth: nonexistent<</SYSTEM>>"))
    assert plan.synth.llm_name == "synth"  # the ensemble's own synthesizer answered the turn
    assert "synth" in plan.notices[0]
    assert "nonexistent" in plan.notices[0]


def test_an_unknown_directive_key_is_a_notice_and_the_line_becomes_instruction_text():
    block = "<<SYSTEM>>\nexlude: fast\nBe terse.<</SYSTEM>>"
    plan = resolve_plan(_catalog(), _ir_with_block(block))

    assert {m.identity for m in plan.members} == {"fast", "deep2", "seeker"}
    assert plan.instruction == "exlude: fast\nBe terse."  # nothing the human typed is dropped
    assert "exlude" in plan.notices[0]


# -------------------------------------------------------------------------------------------
# <<SYSTEM>> include: — adding a model to one turn's panel.
# -------------------------------------------------------------------------------------------


def test_include_adds_a_catalog_llm_that_is_not_a_member_of_the_ensemble():
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>include: synth2<</SYSTEM>>"))

    assert {m.identity for m in plan.members} == {"fast", "deep2", "seeker", "synth2"}
    added = _member(plan, "synth2")
    assert added.spec.model == "openai/synth2"  # joins under its own name, with its own params
    assert plan.notices == ()


def test_include_brings_back_a_tier_skipped_member_at_runnable_effort():
    """`extra` is `effort: skip` at the low tier. Asked back explicitly, it runs at its llm's own
    params — `skip` is a roster instruction and would be nonsense as a provider effort value."""
    plan = resolve_plan(
        _catalog(), _ir_with_block("<<SYSTEM>>include: extra<</SYSTEM>>", model="tiered")
    )

    assert {m.identity for m in plan.members} == {"fast", "deep", "extra"}
    assert "reasoning_effort" not in _member(plan, "extra").spec.params


def test_include_is_applied_last_so_it_wins_over_exclude():
    block = "<<SYSTEM>>\nexclude: fast, deep2\ninclude: fast\n<</SYSTEM>>"
    plan = resolve_plan(_catalog(), _ir_with_block(block))
    assert {m.identity for m in plan.members} == {"fast", "seeker"}


def test_include_composes_with_only_to_build_a_panel_from_scratch():
    block = "<<SYSTEM>>\nonly: fast\ninclude: synth2\n<</SYSTEM>>"
    plan = resolve_plan(_catalog(), _ir_with_block(block))
    assert {m.identity for m in plan.members} == {"fast", "synth2"}


def test_including_a_member_already_on_the_panel_does_not_seat_it_twice():
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>include: fast<</SYSTEM>>"))
    assert [m.identity for m in plan.members] == ["fast", "deep2", "seeker"]


def test_include_of_an_unknown_name_is_a_notice_and_leaves_the_panel_alone():
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>include: synth3<</SYSTEM>>"))

    assert {m.identity for m in plan.members} == {"fast", "deep2", "seeker"}
    assert "synth3" in plan.notices[0]
    assert "Did you mean 'synth'?" in plan.notices[0]


def test_instruction_alone_threads_through_unaffected_by_directives():
    plan = resolve_plan(_catalog(), _ir_with_block("<<SYSTEM>>Answer tersely.<</SYSTEM>>"))
    assert plan.instruction == "Answer tersely."
    assert {m.identity for m in plan.members} == {"fast", "deep2", "seeker"}


def test_legacy_marker_still_works_end_to_end():
    block = "<<CONCLUDING-INSTRUCTION>>Reply in Farsi.<</CONCLUDING-INSTRUCTION>>"
    plan = resolve_plan(_catalog(), _ir_with_block(block))
    assert plan.instruction == "Reply in Farsi."


# ---- output-budget panel skip (`defaults.fanout.skip_below_max_output_tokens`) -----------------


def _budget_catalog(threshold: int) -> object:
    text = dedent(CONFIG) + (
        f"\ndefaults:\n  fanout: {{ skip_below_max_output_tokens: {threshold} }}\n"
    )
    return resolve_catalog(Config.model_validate(yaml.safe_load(text)))


def test_a_small_output_budget_answers_without_the_panel():
    plan = resolve_plan(
        _budget_catalog(1024), _ir(model="filtered", sampling=Sampling(max_output_tokens=40))
    )

    assert plan.skip_fanout
    assert plan.skip_reason == "small_budget"
    assert plan.members == ()
    # The cap still reaches the one call that runs, so the client gets exactly what it asked for.
    assert plan.synth.params["max_tokens"] == 40


def test_a_budget_at_the_threshold_still_fans_out():
    plan = resolve_plan(
        _budget_catalog(1024), _ir(model="filtered", sampling=Sampling(max_output_tokens=1024))
    )

    assert not plan.skip_fanout
    assert plan.skip_reason is None
    assert {m.identity for m in plan.members} == {"fast", "deep2", "seeker"}


def test_no_client_budget_never_skips_the_panel():
    plan = resolve_plan(_budget_catalog(1024), _ir(model="filtered"))

    assert not plan.skip_fanout
    assert plan.skip_reason is None


def test_an_unset_threshold_never_skips_the_panel():
    plan = resolve_plan(_catalog(), _ir(model="filtered", sampling=Sampling(max_output_tokens=40)))

    assert not plan.skip_fanout
    assert plan.skip_reason is None


def test_a_tool_continuation_is_still_a_relay_when_the_budget_is_small():
    messages = (
        MessageIR(role="user", content="hi"),
        MessageIR(role="assistant", content="calling"),
        MessageIR(role="tool", content="result", tool_call_id="call_1"),
    )
    plan = resolve_plan(
        _budget_catalog(1024),
        _ir(model="filtered", messages=messages, sampling=Sampling(max_output_tokens=40)),
    )

    assert plan.skip_reason == "tool_continuation"


def _budget_plan(config: str, **overrides):
    text = dedent(config) + "\ndefaults:\n  fanout: { skip_below_max_output_tokens: 1024 }\n"
    catalog = resolve_catalog(Config.model_validate(yaml.safe_load(text)))
    overrides.setdefault("sampling", Sampling(max_output_tokens=40))
    return resolve_plan(catalog, _ir(model="e", **overrides))


_IMAGE = MessageIR(role="user", content=(ImagePart(url="data:image/png;base64,AA=="),))
_PANEL_NEEDS = [{"web_search": True}, {"messages": (_IMAGE,)}]


def _with_block(block: str, need: dict[str, object]) -> dict[str, object]:
    """``need`` with a ``<<SYSTEM>>`` block added to its (single) user message."""
    (message,) = need.get("messages", (MessageIR(role="user", content="hi"),))
    parts = (
        (TextPart(text=message.content),) if isinstance(message.content, str) else message.content
    )
    content = (*parts, TextPart(text=f"<<SYSTEM>>{block}<</SYSTEM>>"))
    return {**need, "messages": (MessageIR(role="user", content=content),)}


_GUARDS = """
version: 2
llms:
  seer:  { model: openai/seer, search: { web_search_options: {} } }
  solo:  { model: openai/solo, max_input_tokens: 10, capabilities: { vision: false } }
  both:  { model: openai/both, search: { web_search_options: {} } }
ensembles:
  e:
    members: [{ llm: seer }]
    synthesizer: { llm: solo, prompt: p }
prompts:
  p: "synthesize"
"""


@pytest.mark.parametrize("need", _PANEL_NEEDS)
def test_a_small_budget_keeps_the_panel_the_synthesizer_cannot_replace(need):
    plan = _budget_plan(_GUARDS, **need)

    assert not plan.skip_fanout
    assert [m.identity for m in plan.members] == ["seer"]


@pytest.mark.parametrize("need", _PANEL_NEEDS)
def test_a_small_budget_skips_when_the_effective_synthesizer_can_do_it(need):
    plan = _budget_plan(_GUARDS, **_with_block("synth: both", need))

    assert plan.skip_reason == "small_budget"


@pytest.mark.parametrize("strategy", ["vote", "first", "arbitrate"])
def test_a_small_budget_leaves_member_tool_selection_alone(strategy):
    config = _GUARDS.replace("  e:\n", f"  e:\n    tools: {{ strategy: {strategy} }}\n")
    tools = (ToolSpec(name="lookup", description="d", parameters={"type": "object"}),)

    assert _budget_plan(config, tools=tools).skip_fanout == (strategy == "arbitrate")


@pytest.mark.parametrize("cap", [0, -1])
def test_a_cap_of_zero_or_less_is_not_a_small_budget(cap):
    assert not _budget_plan(_GUARDS, sampling=Sampling(max_output_tokens=cap)).skip_fanout


def test_a_small_budget_still_rejects_oversized_input():
    config = _GUARDS.replace("  e:\n", "  e:\n    on_input_overflow: reject\n")
    messages = (MessageIR(role="user", content="x" * 400),)

    with pytest.raises(InvalidRequestError, match="max_input_tokens=10"):
        _budget_plan(config, messages=messages)


def test_a_roster_directive_on_a_small_budget_turn_is_a_notice():
    plan = _budget_plan(_GUARDS, **_with_block("only: seer", {}))

    assert plan.skip_reason == "small_budget"
    assert any("no panel ran" in notice for notice in plan.notices)
