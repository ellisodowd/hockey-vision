"""Multi-object tracking, structured after SoccerNet-Tracking (tracking-by-detection, MOT-format I/O).

Pipeline per frame::

    frame --Detector--> dets (N,6) --Tracker.update--> tracks (M,7) --> MOT .txt / annotated video

Trackers implement :class:`hockey_vision.track.base.Tracker` and are created by name with
:func:`hockey_vision.track.registry.build_tracker`.
"""
