"""Player identification: jersey-number OCR + team color, gated per track.

:class:`hockey_vision.identify.identity.IdentityManager` runs after the tracker each frame and
decides which tracks still need OCR (see its docstring for the state machine).
"""
