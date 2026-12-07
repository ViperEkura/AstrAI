"""Every operator family has to be registered, or its choice can never be honoured.

``op_context`` and ``ASTRAI_OPS`` validate the family name against one set, so a
dispatcher whose name is missing from it silently runs only its default path:
``op_backend(<family>=...)`` raises and the env override is dropped with a
warning. That is what this pins.
"""

from astrai.extension.runtime import context


def _dispatchers():
    from astrai.extension.backend.attention import AttentionDispatcher
    from astrai.extension.backend.gdn import GDNDispatcher, GDNStepDispatcher
    from astrai.extension.backend.mla import MLAAbsorbDispatcher, MLADispatcher
    from astrai.extension.backend.newton_schulz import SymmDispatcher, SyrkDispatcher
    from astrai.extension.backend.rotary import RotaryDispatcher
    from astrai.extension.backend.swiglu import SwiGLUDispatcher

    return [
        AttentionDispatcher(),
        GDNDispatcher(),
        GDNStepDispatcher(),
        MLAAbsorbDispatcher(),
        MLADispatcher(),
        RotaryDispatcher(),
        SwiGLUDispatcher(),
        SyrkDispatcher(),
        SymmDispatcher(),
    ]


def test_every_dispatcher_family_is_registered():
    missing = sorted(
        dispatcher.operation
        for dispatcher in _dispatchers()
        if dispatcher.operation not in context._OPERATIONS
    )
    assert not missing, f"unregistered operator families: {missing}"
