"""Every operator family has to be registered, or its choice can never be honoured.

``op_context`` and ``ASTRAI_OPS`` validate the family name against one set, so a
dispatcher whose name is missing from it silently runs only its default path:
``op_backend(<family>=...)`` raises and the env override is dropped with a
warning. That is what this pins.
"""

from astrai.extension import runtime


def _dispatchers():
    from astrai.extension.attention import (
        attention_dispatcher,
        mla_dispatcher,
        mla_kvcache_dispatcher,
        mla_varlen_dispatcher,
    )
    from astrai.extension.gated_deltanet import gdn_dispatcher, gdn_step_dispatcher
    from astrai.extension.newton_schulz import (
        newton_schulz_dispatcher,
        syrk_dispatcher,
    )
    from astrai.extension.rotary import rotary_dispatcher
    from astrai.extension.swiglu import swiglu_dispatcher

    return [
        attention_dispatcher,
        gdn_dispatcher,
        gdn_step_dispatcher,
        mla_dispatcher,
        mla_kvcache_dispatcher,
        mla_varlen_dispatcher,
        newton_schulz_dispatcher,
        rotary_dispatcher,
        swiglu_dispatcher,
        syrk_dispatcher,
    ]


def test_every_dispatcher_family_is_registered():
    registered = runtime.registered_operations()
    missing = sorted(
        dispatcher.operation
        for dispatcher in _dispatchers()
        if dispatcher.operation not in registered
    )
    assert not missing, f"unregistered operator families: {missing}"
